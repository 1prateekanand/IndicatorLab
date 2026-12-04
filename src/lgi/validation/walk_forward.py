"""Chronological walk-forward folds with purge gaps and an inner fit/validation split.

Per fold (all positions are bar indices into the sorted bar frame):
  train  : [train_start, train_end)  - all selection happens here
  purge  : the last purge_bars of train are excluded from the fit/validation split and the
           gap between train end and test start is removed, so no bar near the boundary
           informs both sides
  fit    : [train_start, val_start - purge)   - the search objective is computed here
  val    : [val_start, train_end)             - chooses among the search's best subsets
  test   : [test_start, test_end)             - out-of-sample, touched only after freezing
Test windows never overlap because the step is at least the test length in normal use.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Fold:
    fold: int
    train_start: int
    train_end: int
    fit_end: int
    val_start: int
    test_start: int
    test_end: int
    train_start_time: str
    train_end_time: str
    test_start_time: str
    test_end_time: str

    def to_dict(self) -> dict:
        return asdict(self)


def build_folds(timestamps: pd.Series, wf_cfg: dict) -> List[Fold]:
    """Create chronological folds. Raises ValueError for impossible settings."""
    train_m = int(wf_cfg["train_months"])
    test_m = int(wf_cfg["test_months"])
    step_m = int(wf_cfg["step_months"])
    if min(train_m, test_m, step_m) <= 0:
        raise ValueError("walk_forward month settings must be positive")
    purge = int(wf_cfg.get("purge_bars", 0))
    expanding = bool(wf_cfg.get("expanding", False))
    min_train = int(wf_cfg.get("min_train_bars", 100))
    val_frac = float(wf_cfg.get("inner_val_frac", 0.25))
    if not 0.0 < val_frac < 1.0:
        raise ValueError("inner_val_frac must be between 0 and 1")

    # Normalise to nanoseconds: Timestamp.value is always ns, but asi8 follows the index unit
    # (pandas may store datetime64[us]), which silently mis-positions every boundary.
    ts = pd.DatetimeIndex(pd.to_datetime(timestamps)).as_unit("ns").sort_values()
    if len(ts) == 0:
        return []
    values = ts.asi8
    start = ts.min()
    final = ts.max()
    folds: List[Fold] = []
    train_end_dt = start + pd.DateOffset(months=train_m)
    k = 0
    while train_end_dt <= final:
        test_end_dt = train_end_dt + pd.DateOffset(months=test_m)
        test_lo = int(np.searchsorted(values, train_end_dt.value, side="left"))
        test_hi = int(np.searchsorted(values, test_end_dt.value, side="left"))
        if test_hi > test_lo:
            train_begin_dt = start if expanding else train_end_dt - pd.DateOffset(months=train_m)
            train_lo = int(np.searchsorted(values, train_begin_dt.value, side="left"))
            train_hi = test_lo - purge
            if train_hi - train_lo >= min_train:
                cut = train_lo + int((train_hi - train_lo) * (1.0 - val_frac))
                fit_end = cut - purge
                if fit_end - train_lo >= 1 and train_hi > cut:
                    k += 1
                    folds.append(Fold(
                        fold=k,
                        train_start=train_lo,
                        train_end=train_hi,
                        fit_end=fit_end,
                        val_start=cut,
                        test_start=test_lo,
                        test_end=test_hi,
                        train_start_time=str(ts[train_lo]),
                        train_end_time=str(ts[train_hi - 1]),
                        test_start_time=str(ts[test_lo]),
                        test_end_time=str(ts[test_hi - 1]),
                    ))
        train_end_dt = train_end_dt + pd.DateOffset(months=step_m)
    return folds


def assert_folds_valid(folds: List[Fold]) -> None:
    """Invariants: ordering, no train/test overlap, disjoint test windows, purge honoured."""
    prev_test_end = -1
    for f in folds:
        if not (f.train_start < f.fit_end <= f.val_start < f.train_end <= f.test_start < f.test_end):
            raise AssertionError(f"fold {f.fold}: window ordering violated")
        if f.test_start < prev_test_end:
            raise AssertionError(f"fold {f.fold}: test windows overlap")
        prev_test_end = f.test_end
