"""Agent 2: group-wise combination search with walk-forward validation.

For one group and one walk-forward fold:
  1. SEARCH on the fit slice; candidates are scored on the fit slice, and the best subset of each
     size is kept. The validation slice then chooses among those subsets.
  2. FREEZE the chosen subset.
  3. TEST on the out-of-sample slice, exactly once for that fold.

The test slice is not passed to the search, and nothing from the test slice influences selection.
Indicators are causal, so computing them on the full history and slicing gives the same values
as computing them on each window alone.
"""

from __future__ import annotations

import logging
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from lgi.backtest.engine import TRADE_COLUMNS, assert_no_overnight, run_backtest
from lgi.backtest.metrics import objective_details, shrunk_profit_factor, trade_statistics
from lgi.backtest.regimes import tag_trades
from lgi.optimization.combine import Component, CandidateKey, combine, make_key, validate_candidate
from lgi.optimization.search import sffs_search
from lgi.runtime import Runtime

log = logging.getLogger("lgi.agent2")


def build_pool(rt: Runtime, group: str) -> Dict[str, List[int]]:
    """{indicator: [variant numbers]} for eligible strategies in one group."""
    pool: Dict[str, List[int]] = {}
    for spec in rt.specs:
        if spec.eligible and spec.group == group:
            pool.setdefault(spec.indicator, []).append(spec.variant)
    for ind in pool:
        pool[ind] = sorted(pool[ind])
    return pool


def _strategy_ids(rt: Runtime) -> Dict[Tuple[str, int], str]:
    return {(s.indicator, s.variant): s.id for s in rt.specs if s.eligible}


def evaluate_key(rt: Runtime, key: CandidateKey, lo: int, hi: int, window_bars: pd.DataFrame,
                 id_of: Dict[Tuple[str, int], str], min_pf: float = float("-inf"),
                 weights: Optional[Dict[Tuple[str, int], float]] = None
                 ) -> Tuple[dict, dict, pd.DataFrame, int]:
    """Combine component signals over bars [lo, hi), run the engine and score the result.

    With min_pf set, the objective prunes candidates whose raw profit factor cannot beat it
    (status PRUNED_PF, score -inf). The raw profit factor is always returned in details["raw_pf"].
    """
    comps = []
    for ind, variant in key:
        sid = id_of[(ind, variant)]
        entry, exit_l, exit_s, _ = rt.signals(sid)
        w = None if weights is None else weights.get((ind, variant))
        comps.append(Component(sid, ind, entry[lo:hi], exit_l[lo:hi], exit_s[lo:hi], weight=w))
    entry, exit_l, exit_s, conflicts = combine(comps, rt.cfg["combination"])
    name = "+".join(c.strategy_id for c in comps)
    trades = run_backtest(window_bars, entry, exit_l, exit_s, rt.cfg, name)
    assert_no_overnight(trades)
    # Tag each trade with the causal regime at its entry bar (flags come from the full history, sliced).
    flags = rt.regime_flags().iloc[lo:hi].reset_index(drop=True)
    trades = tag_trades(trades, window_bars["timestamp"], flags)
    stats = trade_statistics(trades, rt.cfg)
    obj = objective_details(stats, rt.cfg, len(key), min_pf)
    return stats, obj, trades, conflicts


def _entry_correlation(rt: Runtime, members, id_of, lo: int, hi: int) -> np.ndarray:
    """Pearson correlation matrix of entry_dir signals over bars [lo, hi). Constant signals give NaN."""
    rows = np.vstack([rt.signals(id_of[m])[0][lo:hi].astype(float) for m in members])
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.atleast_2d(np.corrcoef(rows))
    np.fill_diagonal(corr, 1.0)
    return corr


def run_group_fold(rt: Runtime, group: str, fold: dict, trades_dir: str) -> dict:
    """Search on fit, pick on validation, then test once on out-of-sample. Returns a JSON-able record."""
    cfg = rt.cfg
    rt.ensure_catalogue()
    pool = build_pool(rt, group)
    base = {"group": group, "fold": fold["fold"], "fold_window": fold}
    if not pool:
        return {**base, "status": "NO_ELIGIBLE_STRATEGIES", "members": [], "test": None}

    id_of = _strategy_ids(rt)
    fit_lo, fit_hi = fold["train_start"], fold["fit_end"]
    val_lo, val_hi = fold["val_start"], fold["train_end"]
    fit_bars = rt.slice_bars(fit_lo, fit_hi)
    val_bars = rt.slice_bars(val_lo, val_hi)

    # ---- fit-only inputs (computed once per fold; validation and test reuse them unchanged) ----
    members = [(ind, v) for ind in sorted(pool) for v in pool[ind]]
    # Standalone shrunk profit factor on the fit slice: weight = max(0, PF_shrunk - 1).
    fit_weights: Dict[Tuple[str, int], float] = {}
    for member in members:
        s1, _, _, _ = evaluate_key(rt, (member,), fit_lo, fit_hi, fit_bars, id_of)
        spf = shrunk_profit_factor(s1, cfg["objective"])
        fit_weights[member] = max(0.0, spf - 1.0) if not math.isnan(spf) else 0.0
    # Pairwise Pearson correlation of entry signals on the fit slice only.
    corr_matrix = _entry_correlation(rt, members, id_of, fit_lo, fit_hi)
    corr_index = {m: i for i, m in enumerate(members)}

    def correlation(a: Tuple[str, int], b: Tuple[str, int]) -> float:
        if a not in corr_index or b not in corr_index:
            return float("nan")
        return float(corr_matrix[corr_index[a], corr_index[b]])

    def evaluate(key: CandidateKey, min_pf: float) -> Dict[str, object]:
        s_fit, o_fit, _, _ = evaluate_key(rt, key, fit_lo, fit_hi, fit_bars, id_of, min_pf, weights=fit_weights)
        fit_score = o_fit["score"]
        if fit_score == float("-inf"):
            # Pruned or below the trade floor: the validation backtest is skipped entirely.
            return {
                "fit": fit_score, "fit_pf": o_fit["raw_pf"], "val": float("-inf"),
                "fit_trades": s_fit["Total Trades"], "val_trades": None,
                "pruned": o_fit["status"] == "PRUNED_PF",
            }
        s_val, o_val, _, _ = evaluate_key(rt, key, val_lo, val_hi, val_bars, id_of, weights=fit_weights)
        return {
            "fit": fit_score, "fit_pf": o_fit["raw_pf"], "val": o_val["score"],
            "fit_trades": s_fit["Total Trades"], "val_trades": s_val["Total Trades"],
            "pruned": False,
        }

    search_cfg = cfg["search"]
    sr = sffs_search(
        correlation=correlation,
        max_correlation=search_cfg.get("max_correlation"),
        pool=pool,
        evaluate=evaluate,
        search_cfg=search_cfg,
        min_gain=float(search_cfg["min_gain"]),
        patience=int(search_cfg["patience"]),
        max_iters=int(search_cfg["max_iters"]),
        max_evals=int(search_cfg["max_evals"]),
        max_features=search_cfg.get("max_features"),
    )
    record = {
        **base,
        "status": "SELECTED" if sr.selected else sr.stop_reason.upper(),
        "stop_reason": sr.stop_reason,
        "iterations": sr.iterations,
        "evaluations": sr.evaluations,
        "members": [f"{i}#{v}" for i, v in (sr.selected or ())],
        "selected_fit": sr.selected_fit,
        "selected_val": sr.selected_val,
        "best_subset": [f"{i}#{v}" for i, v in (sr.best_subset or ())],
        "best_fit": sr.best_fit,
        "best_pf": sr.best_pf,
        "memo_hits": sr.memo_hits,
        "pruned_evaluations": sr.pruned,
        "correlation_skips": sr.correlation_skips,
        "fit_weights": {f"{i}#{v}": round(w, 6) for (i, v), w in fit_weights.items()},
        "added": sr.added,
        "removed": sr.removed,
        "size_candidates": sr.size_candidates,
        "history": sr.history,
        "test": None,
        "test_trades_path": None,
    }
    if sr.selected is None:
        return record

    # Freeze: from here on the chosen subset is fixed. The test window is touched exactly once.
    test_lo, test_hi = fold["test_start"], fold["test_end"]
    test_bars = rt.slice_bars(test_lo, test_hi)
    stats, obj, trades, conflicts = evaluate_key(rt, sr.selected, test_lo, test_hi, test_bars, id_of,
                                                 weights=fit_weights)
    trades_path = f"{trades_dir}/{group}_fold{fold['fold']:03d}_test.csv"
    trades.to_csv(trades_path, index=False)
    record["test"] = {**stats, "objective": obj["score"], "objective_status": obj["status"],
                      "conflict_bars": conflicts}
    record["test_trades_path"] = trades_path
    log.info("agent2 group=%s fold=%d members=%d test_trades=%d",
             group, fold["fold"], len(sr.selected), stats["Total Trades"])
    return record


def summarise_group(rt: Runtime, group: str, fold_records: List[dict]) -> dict:
    """Out-of-sample aggregate across folds for one group. Built only from test trades."""
    frames = []
    selected = 0
    for rec in fold_records:
        if rec.get("test") and rec.get("test_trades_path"):
            selected += 1
            frames.append(pd.read_csv(rec["test_trades_path"]))
    initial = float(rt.cfg["costs"]["initial_balance"])
    if frames:
        trades = pd.concat(frames, ignore_index=True)
        trades = trades.sort_values("Entry Time", kind="mergesort").reset_index(drop=True)
        trades["Balance After (INR)"] = (initial + trades["Trade P&L (INR)"].cumsum()).round(2)
        trades["Balance Before (INR)"] = (
            trades["Balance After (INR)"].shift(1).fillna(initial)
        )
    else:
        trades = pd.DataFrame(columns=TRADE_COLUMNS)
    stats = trade_statistics(trades, rt.cfg)
    obj = objective_details(stats, rt.cfg, n_indicators=0)
    return {
        "group": group,
        "folds_total": len(fold_records),
        "folds_with_selection": selected,
        "oos_stats": stats,
        "oos_objective_note": "objective computed without complexity term; reporting only",
        "oos_pf_capped": obj["pf_capped"],
    }
