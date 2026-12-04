"""Combination rules and candidate validity (Agent 2 building blocks).

A candidate is a set of (indicator, strategy variant) pairs. Rules:
  * exactly one strategy variant per indicator; no duplicate indicators;
  * indicators come from one group only (Agent 2 runs group by group);
  * entry combination, one of:
      - ``and``      : every component agrees (unanimous)
      - ``vote``     : count of agreeing components reaches a threshold
      - ``weighted`` : continuous conviction S_t = sum_i w_i * entry_dir_i in [-1, 1];
                       long when S_t >= buy_threshold, short when S_t <= sell_threshold
  * exit combination, one of:
      - ``any``      : exit when any component exit fires
      - ``majority`` : exit when more than half of the components fire
      - ``weighted`` : exit conviction S_exit = sum_i w_i * exit_i in [0, 1];
                       exit when S_exit >= exit_threshold

Weights are normalised to sum to 1. Priority per component: an explicit ``combination.weights``
entry for its indicator, then the component's own weight (Agent 2 sets this from fit-slice
profit factors), then 1.0. If every weight in a candidate is zero, all components get equal weight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class Component:
    strategy_id: str
    indicator: str
    entry_dir: np.ndarray        # int8 per bar: +1 long, -1 short, 0 none
    exit_long: np.ndarray        # bool per bar: exit a long position
    exit_short: np.ndarray       # bool per bar: exit a short position
    weight: Optional[float] = None   # fit-derived weight; None -> config weight, then 1.0


CandidateKey = Tuple[Tuple[str, int], ...]   # sorted ((indicator, variant), ...)


def make_key(pairs: Iterable[Tuple[str, int]]) -> CandidateKey:
    return tuple(sorted(pairs))


def validate_candidate(key: CandidateKey, group_of: Dict[str, str], group: str) -> List[str]:
    """Return a list of violations (empty when the candidate is valid)."""
    errors: List[str] = []
    indicators = [ind for ind, _ in key]
    if len(indicators) != len(set(indicators)):
        errors.append("duplicate indicator in candidate")
    for ind in indicators:
        if group_of.get(ind) != group:
            errors.append(f"indicator {ind} is not in group {group}")
    if not key:
        errors.append("empty candidate")
    return errors


def vote_threshold(k: int, mode_cfg: Dict) -> int:
    """Minimum agreeing components needed for a vote entry, given k components."""
    frac = mode_cfg.get("vote_fraction")
    if frac is not None:
        return max(1, min(k, int(math.ceil(float(frac) * k))))
    return max(1, min(k, int(mode_cfg.get("vote_threshold", 1))))


def resolve_weights(components: Sequence[Component], combo_cfg: Dict) -> np.ndarray:
    """Normalised component weights (sum to 1). See the module docstring for priority."""
    k = len(components)
    if k == 0:
        raise ValueError("resolve_weights() needs at least one component")
    configured = combo_cfg.get("weights") or {}
    raw = []
    for comp in components:
        if comp.indicator in configured:
            w = float(configured[comp.indicator])
        elif comp.weight is not None:
            w = float(comp.weight)
        else:
            w = 1.0
        if math.isnan(w):
            raise ValueError(f"weight for {comp.indicator} is NaN")
        raw.append(max(0.0, w))
    arr = np.asarray(raw, dtype=float)
    total = arr.sum()
    if total <= 0.0:
        return np.full(k, 1.0 / k)
    return arr / total


def _check_weighted_thresholds(combo_cfg: Dict) -> Tuple[float, float, float]:
    buy = float(combo_cfg.get("buy_threshold", 0.30))
    sell = float(combo_cfg.get("sell_threshold", -0.30))
    exit_t = float(combo_cfg.get("exit_threshold", 0.50))
    if not (0.0 < buy <= 1.0):
        raise ValueError("buy_threshold must be in (0, 1]")
    if not (-1.0 <= sell < 0.0):
        raise ValueError("sell_threshold must be in [-1, 0)")
    if buy <= sell:
        raise ValueError("buy_threshold must be greater than sell_threshold, or long and short both fire")
    if not (0.0 < exit_t <= 1.0):
        raise ValueError("exit_threshold must be in (0, 1]")
    return buy, sell, exit_t


def combine(components: Sequence[Component], combo_cfg: Dict) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Combine component signals into one entry_dir / exit_long / exit_short set.

    Returns (entry_dir, exit_long, exit_short, conflict_bars).
    """
    if not components:
        raise ValueError("combine() needs at least one component")
    k = len(components)
    n = len(components[0].entry_dir)
    mode = combo_cfg.get("mode", "vote")
    exit_mode = combo_cfg.get("exit_mode", "any")
    conflict = np.zeros(n, dtype=bool)

    if mode == "weighted" or exit_mode == "weighted":
        w = resolve_weights(components, combo_cfg)

    if mode == "weighted":
        buy, sell, _ = _check_weighted_thresholds(combo_cfg)
        score = np.zeros(n, dtype=float)
        for wi, comp in zip(w, components):
            score += wi * comp.entry_dir.astype(float)
        long_fire = score >= buy
        short_fire = score <= sell
        conflict = long_fire & short_fire
        entry = np.zeros(n, dtype=np.int8)
        entry[long_fire & ~conflict] = 1
        entry[short_fire & ~conflict] = -1
    else:
        longs = np.zeros(n, dtype=int)
        shorts = np.zeros(n, dtype=int)
        for comp in components:
            longs += (comp.entry_dir > 0).astype(int)
            shorts += (comp.entry_dir < 0).astype(int)
        if mode == "and":
            entry = np.zeros(n, dtype=np.int8)
            entry[longs == k] = 1
            entry[shorts == k] = -1
        elif mode == "vote":
            t = vote_threshold(k, combo_cfg)
            both = (longs >= t) & (shorts >= t)
            conflict = both
            entry = np.zeros(n, dtype=np.int8)
            entry[(longs >= t) & ~both] = 1
            entry[(shorts >= t) & ~both] = -1
        else:
            raise ValueError(f"Unknown combination mode {mode!r}")

    if exit_mode == "weighted":
        _, _, exit_t = _check_weighted_thresholds(combo_cfg)
        exit_long_score = np.zeros(n, dtype=float)
        exit_short_score = np.zeros(n, dtype=float)
        for wi, comp in zip(w, components):
            exit_long_score += wi * comp.exit_long.astype(float)
            exit_short_score += wi * comp.exit_short.astype(float)
        exit_long = exit_long_score >= exit_t
        exit_short = exit_short_score >= exit_t
    elif exit_mode == "any":
        exit_long = np.zeros(n, dtype=bool)
        exit_short = np.zeros(n, dtype=bool)
        for comp in components:
            exit_long |= comp.exit_long
            exit_short |= comp.exit_short
    elif exit_mode == "majority":
        exit_l_count = np.zeros(n, dtype=int)
        exit_s_count = np.zeros(n, dtype=int)
        for comp in components:
            exit_l_count += comp.exit_long.astype(int)
            exit_s_count += comp.exit_short.astype(int)
        exit_long = exit_l_count * 2 > k
        exit_short = exit_s_count * 2 > k
    else:
        raise ValueError(f"Unknown exit_mode {exit_mode!r}")
    return entry, exit_long, exit_short, int(conflict.sum())
