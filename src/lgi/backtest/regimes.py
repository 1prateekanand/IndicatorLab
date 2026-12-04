"""Market regime tagging. All classification is causal: a bar's regime uses only that bar and earlier bars.

Regimes (flags may overlap, so a trade can count toward more than one regime):
  * trending : ADX_14 > adx_threshold
  * sideways : CHOP_14 > chop_threshold and not trending
  * volatile : ATRP_14 > its trailing quantile over the previous ``atr_window`` bars (the trailing
               window includes the current bar and nothing after it)

The flags are computed once on the full indicator frame and then sliced, so a fold window sees
exactly the labels it would have seen in real time. Missing source columns yield all-False flags.
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import pandas as pd

REGIME_NAMES = ("trending", "sideways", "volatile")
ADX_COL = "ADX_14"
CHOP_COL = "CHOP_14"
ATR_COL = "ATRP_14"


def compute_regime_flags(frame: pd.DataFrame, obj_cfg: Dict) -> pd.DataFrame:
    adx_t = float(obj_cfg.get("regime_adx_threshold", 25.0))
    chop_t = float(obj_cfg.get("regime_chop_threshold", 61.8))
    q = float(obj_cfg.get("regime_vol_quantile", 0.75))
    window = int(obj_cfg.get("regime_atr_window", 750))
    n = len(frame)
    out = pd.DataFrame(False, index=frame.index, columns=list(REGIME_NAMES))
    if ADX_COL in frame:
        trending = frame[ADX_COL].to_numpy(dtype=float) > adx_t          # NaN compares False
        out["trending"] = trending
    else:
        trending = np.zeros(n, dtype=bool)
    if CHOP_COL in frame:
        chop = frame[CHOP_COL].to_numpy(dtype=float) > chop_t
        out["sideways"] = chop & ~trending
    if ATR_COL in frame:
        atr = frame[ATR_COL].astype(float)
        # rolling(...).quantile is trailing: the value at bar t depends on bars t-window+1 .. t only.
        trail_q = atr.rolling(window=window, min_periods=window).quantile(q)
        out["volatile"] = (atr > trail_q).fillna(False).to_numpy(dtype=bool)
    return out.reset_index(drop=True)


def tag_trades(trades: pd.DataFrame, bar_timestamps: Sequence, flags: pd.DataFrame) -> pd.DataFrame:
    """Add boolean ``regime_<name>`` columns to ``trades`` from the flags at each trade's Entry Time.

    ``bar_timestamps`` and ``flags`` must be aligned to the same bars as the engine's input.
    """
    out = trades.copy()
    if out.empty:
        for name in REGIME_NAMES:
            out[f"regime_{name}"] = pd.Series(dtype=bool)
        return out
    ts = pd.to_datetime(pd.Series(bar_timestamps)).to_numpy(dtype="datetime64[ns]")
    entry = pd.to_datetime(out["Entry Time"]).to_numpy(dtype="datetime64[ns]")
    idx = np.clip(np.searchsorted(ts, entry, side="left"), 0, len(ts) - 1)
    for name in REGIME_NAMES:
        out[f"regime_{name}"] = flags[name].to_numpy(dtype=bool)[idx]
    return out
