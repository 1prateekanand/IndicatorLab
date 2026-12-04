"""Sequential forward floating search over (indicator, strategy variant) candidates.

  * FORWARD : add the (indicator, variant) pair with the best fit score (ties broken by raw fit PF)
  * FLOAT   : while the set has at least two members, drop a member if the smaller set beats the best
              fit score recorded at its size by at least min_gain
  * GATE    : the running best (best_score, best_pf) only moves when BOTH the candidate's fit score and
              its raw fit profit factor strictly improve. Patience counts iterations where either fails.
  * PRUNE   : evaluate(key, min_pf) receives the running best_pf. A fit window whose raw PF cannot beat it
              is pruned (fit score -inf) and its validation backtest is skipped.
  * MEMO    : each subset (frozenset of members) is evaluated at most once per search.
  * FINAL   : among the best fit subset of each size >= MIN_COMBINATION_SIZE (2), choose the highest
              VALIDATION score.

Only the fit slice drives the search, and only the validation slice chooses the final subset.
The out-of-sample test slice is never passed to this module.

Pruning caveat: a pruned candidate is never recorded as a size-best, so final selection only considers
subsets that improved the running raw PF when they were evaluated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from lgi.optimization.combine import CandidateKey, make_key

# A selected strategy must combine at least this many indicators. Single-indicator subsets are still
# evaluated because SFFS grows from them, but they can never be the final choice.
MIN_COMBINATION_SIZE = 2

NEG_INF = float("-inf")

# correlation(member_a, member_b) -> Pearson rho of entry signals on the fit slice; NaN means unknown.
Correlation = Callable[[Tuple[str, int], Tuple[str, int]], float]

# evaluate(key, min_pf) -> {"fit", "fit_pf", "val", "fit_trades", "val_trades", "pruned"}
#   fit      : objective score on the fit slice (-inf when pruned or below the trade floor)
#   fit_pf   : raw profit factor on the fit slice (returned even when pruned)
#   val      : objective score on the validation slice (-inf when fit was pruned)
Evaluate = Callable[[CandidateKey, float], Dict[str, object]]


@dataclass
class SearchResult:
    selected: Optional[CandidateKey]
    selected_fit: float = float("nan")
    selected_val: float = float("nan")
    iterations: int = 0
    evaluations: int = 0
    stop_reason: str = ""
    added: List[str] = field(default_factory=list)
    removed: List[str] = field(default_factory=list)
    history: List[dict] = field(default_factory=list)
    size_candidates: List[dict] = field(default_factory=list)
    best_subset: Optional[CandidateKey] = None
    best_fit: float = float("nan")
    best_pf: float = float("nan")
    memo_hits: int = 0
    pruned: int = 0
    correlation_skips: int = 0


def _safe(x) -> float:
    """Map None, non-numeric and NaN to -inf so that comparisons never see NaN."""
    if x is None:
        return NEG_INF
    try:
        value = float(x)
    except (TypeError, ValueError):
        return NEG_INF
    return NEG_INF if math.isnan(value) else value


def _correlated_with_members(candidate: Tuple[str, int], members: Sequence[Tuple[str, int]],
                             correlation: Optional[Correlation], max_correlation: Optional[float]) -> bool:
    """True when |rho| between the candidate and any member exceeds max_correlation.

    NaN correlations (for example a constant signal) are treated as uncorrelated and never exclude.
    """
    if correlation is None or max_correlation is None:
        return False
    for member in members:
        rho = correlation(candidate, member)
        if rho is None or math.isnan(rho):
            continue
        if abs(rho) > max_correlation:
            return True
    return False


def sffs_search(
    pool: Dict[str, Sequence[int]],
    evaluate: Evaluate,
    search_cfg: Dict,
    min_gain: float,
    patience: int,
    max_iters: int,
    max_evals: int,
    max_features: Optional[int],
    correlation: Optional[Correlation] = None,
    max_correlation: Optional[float] = None,
) -> SearchResult:
    """Run the search over ``pool`` = {indicator_id: [variant numbers]}.

    ``pool`` must already be restricted to eligible strategies from a single group.
    """
    indicators = sorted(pool)
    if max_correlation is not None and not (0.0 < float(max_correlation) <= 1.0):
        raise ValueError("max_correlation must be in (0, 1]")
    cap = len(indicators) if max_features is None else min(int(max_features), len(indicators))
    if max_features is not None and int(max_features) < MIN_COMBINATION_SIZE:
        raise ValueError(f"max_features must allow at least {MIN_COMBINATION_SIZE} indicators per combination")
    if len(indicators) < MIN_COMBINATION_SIZE:
        # Nothing to combine: the group has fewer indicators than the minimum combination size.
        return SearchResult(None, stop_reason="fewer_indicators_than_minimum_combination")

    eval_cache: Dict[frozenset, Tuple[float, float]] = {}   # memo: frozenset -> (fit score, fit raw PF)
    records: Dict[CandidateKey, Dict[str, object]] = {}     # full records keyed by sorted candidate
    evals = 0
    correlation_skips = 0
    memo_hits = 0
    pruned_count = 0

    best_score = NEG_INF
    best_pf = NEG_INF
    best_subset: Optional[CandidateKey] = None

    def score(key: CandidateKey) -> Dict[str, object]:
        nonlocal evals, memo_hits, pruned_count
        fk = frozenset(key)
        if fk in eval_cache:
            # Memo hit: the stored result is reused, no backtest is run. Pruned entries stay valid because
            # the running best_pf only ever increases, so a candidate pruned against an older best is also
            # below the current one.
            memo_hits += 1
            return records[key]
        rec = evaluate(key, best_pf)
        evals += 1
        if rec.get("pruned"):
            pruned_count += 1
        records[key] = rec
        eval_cache[fk] = (_safe(rec.get("fit")), _safe(rec.get("fit_pf")))
        return rec

    def batch(keys: List[CandidateKey]) -> List[Dict[str, object]]:
        return [score(k) for k in keys]

    current: CandidateKey = ()
    best_fit_by_size: Dict[int, float] = {}
    best_key_by_size: Dict[int, CandidateKey] = {}
    added: List[str] = []
    removed: List[str] = []
    history: List[dict] = []
    no_improve = 0
    reason = "max_iters"
    it = 0

    def remember(key: CandidateKey) -> None:
        fit = _safe(records[key].get("fit"))
        size = len(key)
        if fit > best_fit_by_size.get(size, NEG_INF):
            best_fit_by_size[size] = fit
            best_key_by_size[size] = key

    for it in range(1, int(max_iters) + 1):
        if evals >= max_evals:
            reason = "max_evals"
            break
        present = {ind for ind, _ in current}
        extensions: List[CandidateKey] = []
        for ind in indicators:
            if ind in present:
                continue
            for variant in pool[ind]:
                if _correlated_with_members((ind, variant), current, correlation, max_correlation):
                    correlation_skips += 1          # redundant signal: do not double-count
                    continue
                extensions.append(make_key(list(current) + [(ind, variant)]))
        if not extensions:
            reason = "no_candidates_left"
            break
        if len(current) >= cap:
            reason = "max_features_reached"
            break

        recs = batch(extensions)
        # Rank by fit score; when every extension is pruned (all -inf), fall back to raw fit PF so the
        # search still grows in a defined direction.
        best_idx = max(range(len(extensions)),
                       key=lambda i: (_safe(recs[i].get("fit")), _safe(recs[i].get("fit_pf")), -i))
        current = extensions[best_idx]
        added_pair = next(p for p in current if p[0] not in present)
        added.append(f"{added_pair[0]}#{added_pair[1]}")
        remember(current)

        while len(current) >= 2 and evals < max_evals:
            drop_keys = [tuple(p for p in current if p != r) for r in current]
            drop_recs = batch(drop_keys)
            j = max(range(len(drop_keys)),
                    key=lambda i: (_safe(drop_recs[i].get("fit")), _safe(drop_recs[i].get("fit_pf")), -i))
            size = len(drop_keys[j])
            if _safe(drop_recs[j].get("fit")) > best_fit_by_size.get(size, NEG_INF) + min_gain:
                dropped = current[j]
                removed.append(f"{dropped[0]}#{dropped[1]}")
                current = drop_keys[j]
                remember(current)
            else:
                break

        # Dual gate: both the fit score and the raw fit PF must strictly improve the running best.
        cand = records[current]
        cand_score = _safe(cand.get("fit"))
        cand_pf = _safe(cand.get("fit_pf"))
        improved = cand_score > best_score + min_gain and cand_pf > best_pf
        if improved:
            best_score = cand_score
            best_pf = cand_pf
            best_subset = current
            no_improve = 0
        else:
            no_improve += 1

        history.append({
            "iteration": it,
            "size": len(current),
            "members": [f"{i}#{v}" for i, v in current],
            "candidate_fit": None if cand_score == NEG_INF else cand_score,
            "candidate_pf": None if cand_pf == NEG_INF else cand_pf,
            "best_fit": None if best_score == NEG_INF else best_score,
            "best_pf": None if best_pf == NEG_INF else best_pf,
            "improved": improved,
            "no_improve_iters": no_improve,
            "evaluations": evals,
            "memo_hits": memo_hits,
        })
        if no_improve >= int(patience):
            reason = "patience"
            break

    size_candidates = []
    for size in sorted(best_key_by_size):
        key = best_key_by_size[size]
        rec = records[key]
        size_candidates.append({
            "size": size, "members": [f"{i}#{v}" for i, v in key],
            "fit": rec.get("fit"), "val": rec.get("val"), "fit_trades": rec.get("fit_trades"),
            "val_trades": rec.get("val_trades"),
        })

    common = dict(iterations=it, evaluations=evals, added=added, removed=removed, history=history,
                  correlation_skips=correlation_skips,
                  size_candidates=size_candidates, best_subset=best_subset,
                  best_fit=None if best_score == NEG_INF else best_score,
                  best_pf=None if best_pf == NEG_INF else best_pf,
                  memo_hits=memo_hits, pruned=pruned_count)

    if not best_key_by_size:
        return SearchResult(None, stop_reason="no_valid_subset", **common)

    # Final choice is restricted to multi-indicator subsets (confluence). Single-indicator subsets
    # remain in size_candidates for reporting only.
    multi = [k for size, k in best_key_by_size.items() if size >= MIN_COMBINATION_SIZE]
    if not multi:
        return SearchResult(None, stop_reason="no_multi_indicator_subset", **common)
    finals = [(_safe(records[k].get("val")), -len(k), k) for k in multi]
    best_val, _, chosen = max(finals, key=lambda t: (t[0], t[1]))
    if best_val <= 0.0:
        return SearchResult(None, stop_reason="no_positive_validation", **common)
    return SearchResult(
        selected=chosen,
        selected_fit=_safe(records[chosen].get("fit")),
        selected_val=_safe(records[chosen].get("val")),
        stop_reason=reason,
        **common,
    )
