"""Synthetic 1-minute bars for SMOKE TESTS ONLY.

These series are generated, not market data. They exist so the test suite and the LangGraph
pipeline can run end-to-end in an environment without the NIFTY files. Any result produced
from them is labelled SYNTHETIC in the reports and must never be presented as NIFTY performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def make_synthetic_minute_bars(n_days: int = 400, seed: int = 7, start: str = "2020-01-01") -> pd.DataFrame:
    """Weekday sessions 09:15-15:29 (375 one-minute bars each) with regime-switching drift."""
    rng = np.random.default_rng(seed)
    days = pd.bdate_range(start=start, periods=n_days)
    frames = []
    price = 12000.0
    for day in days:
        minutes = pd.date_range(day + pd.Timedelta(hours=9, minutes=15), periods=375, freq="1min")
        regime = rng.choice([-1, 0, 1], p=[0.3, 0.3, 0.4])
        drift = regime * 0.02
        steps = rng.normal(drift, 1.0, 375)
        closes = price + np.cumsum(steps)
        opens = np.concatenate([[price], closes[:-1]])
        spread = np.abs(rng.normal(0, 0.8, 375)) + 0.2
        highs = np.maximum(opens, closes) + spread
        lows = np.minimum(opens, closes) - spread
        volume = rng.integers(200, 2000, 375).astype(float) * (1 + 0.5 * (np.abs(steps) > 1.0))
        frames.append(pd.DataFrame({
            "timestamp": minutes, "open": opens, "high": highs, "low": lows,
            "close": closes, "volume": volume,
        }))
        price = float(closes[-1]) + rng.normal(0, 5.0)  # overnight gap
    out = pd.concat(frames, ignore_index=True)
    out["open"] = out["open"].round(2)
    out["high"] = out["high"].round(2)
    out["low"] = out["low"].round(2)
    out["close"] = out["close"].round(2)
    return out
