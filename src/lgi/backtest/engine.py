"""Single shared backtest engine for individual and combined strategies.

Execution model (ported from IL_running_ind_through_data.ipynb, CELL 3, with the signal
interface split into entry and exit):

  * A signal read at the close of bar t is executed at the OPEN of bar t+1.
  * Entries are only queued while flat. Exits are queued while in a position.
  * Stop-loss and target are checked on the bar of entry as well, after the fill.
    If both levels are inside one bar, the stop is assumed first (conservative).
  * Max-hold exits at the bar close. Square-off exits at the close of the last bar of the
    session. No position is held overnight.
  * Prices are rounded to 2 decimals. Round-trip cost in points is deducted once per trade.
  * Points P&L is per 1 lot. Rupee P&L = net points * rupees_per_point.
    The account balance compounds the rupee P&L (sizing is fixed at one lot).

Individual and combined strategies both call ``run_backtest``. No other engine computes
performance.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd

TRADE_COLUMNS = [
    "Strategy", "Session", "Entry Time", "Exit Time", "Side", "Entry Price", "Exit Price",
    "Gross P&L (points)", "Net P&L (points)", "Trade P&L (INR)", "Balance Before (INR)",
    "Balance After (INR)", "Bars Held", "Exit Reason",
]


def _round2(value: float) -> float:
    return round(float(value), 2)


def run_backtest(
    bars: pd.DataFrame,
    entry_dir: np.ndarray,
    exit_long: np.ndarray,
    exit_short: np.ndarray,
    cfg: Dict,
    name: str,
) -> pd.DataFrame:
    """Simulate trades on ``bars`` (columns: timestamp, open, high, low, close, bar_end, session).

    entry_dir: int array, +1 queue a long entry, -1 queue a short entry, 0 nothing.
    exit_long / exit_short: bool arrays, exit an open long / short position.
    cfg: dict with costs (initial_balance, rupees_per_point, cost_points_per_trade) and
         backtest (stop_loss_pct, target_r_multiple, max_hold_bars, trade_direction).
    """
    bt = cfg["backtest"]
    max_hold = bt.get("max_hold_bars")
    if max_hold is not None and int(max_hold) < 1:
        raise ValueError("max_hold_bars must be >= 1")
    n = len(bars)
    if n == 0:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    entry_dir = np.asarray(entry_dir, dtype=np.int8)
    exit_long = np.asarray(exit_long, dtype=bool)
    exit_short = np.asarray(exit_short, dtype=bool)
    if not (len(entry_dir) == len(exit_long) == len(exit_short) == n):
        raise ValueError("Signal arrays must match the number of bars")

    costs = cfg["costs"]
    initial_balance = float(costs["initial_balance"])
    if initial_balance < 0 or not np.isfinite(initial_balance):
        raise ValueError("initial_balance must be finite and non-negative")
    cost_points = float(costs["cost_points_per_trade"])
    if cost_points < 0:
        raise ValueError("cost_points_per_trade cannot be negative")
    rupees_per_point = float(costs["rupees_per_point"])
    direction = bt.get("trade_direction", "both")
    if direction not in ("both", "long", "short"):
        raise ValueError("trade_direction must be both, long or short")
    stop_pct = bt.get("stop_loss_pct")
    target_r = bt.get("target_r_multiple")
    if stop_pct is not None and float(stop_pct) <= 0:
        raise ValueError("stop_loss_pct must be positive when set")

    ts = pd.to_datetime(bars["timestamp"]).reset_index(drop=True)
    o = bars["open"].to_numpy(dtype=float)
    h = bars["high"].to_numpy(dtype=float)
    lo = bars["low"].to_numpy(dtype=float)
    c = bars["close"].to_numpy(dtype=float)
    session = bars["session"].to_numpy()

    trades = []
    balance = _round2(initial_balance)

    # Day segmentation (bars are already sorted by time and never cross sessions).
    boundaries = np.flatnonzero(np.r_[True, session[1:] != session[:-1]])
    boundaries = np.r_[boundaries, n]

    for d in range(len(boundaries) - 1):
        lo_i, hi_i = int(boundaries[d]), int(boundaries[d + 1])
        day_idx = np.arange(lo_i, hi_i)
        position = 0
        entry_price = np.nan
        entry_index = -1
        entry_step = -1
        stop_price = np.nan
        target_price = np.nan
        pending_entry = 0
        pending_exit = False

        def close_trade(i: int, price: float, reason: str, step: int) -> None:
            nonlocal position, balance
            exit_px = _round2(price)
            entry_px = _round2(entry_price)
            gross = _round2((exit_px - entry_px) * position)
            net = _round2(gross - cost_points)
            pnl_inr = _round2(net * rupees_per_point)
            before = balance
            balance = _round2(balance + pnl_inr)
            trades.append({
                "Strategy": name,
                "Session": str(session[entry_index]),
                "Entry Time": ts.iloc[entry_index],
                "Exit Time": ts.iloc[i],
                "Side": "LONG" if position == 1 else "SHORT",
                "Entry Price": entry_px,
                "Exit Price": exit_px,
                "Gross P&L (points)": gross,
                "Net P&L (points)": net,
                "Trade P&L (INR)": pnl_inr,
                "Balance Before (INR)": before,
                "Balance After (INR)": balance,
                "Bars Held": max(0, step - entry_step),
                "Exit Reason": reason,
            })
            position = 0

        # Exit Time consistently identifies the bar containing the fill; OHLC bars do not
        # provide an exact timestamp for intrabar executions.
        last_step = len(day_idx) - 1
        for step, i in enumerate(day_idx):
            # A. Exit queued at the previous close executes at this open.
            if position and pending_exit:
                close_trade(i, o[i], "strategy_exit", step)
                pending_exit = False

            # B. Entry queued at the previous close executes at this open (only when flat).
            if position == 0 and pending_entry != 0:
                allowed = not ((direction == "long" and pending_entry < 0)
                               or (direction == "short" and pending_entry > 0))
                if allowed:
                    position = int(pending_entry)
                    entry_index = i
                    entry_step = step
                    entry_price = _round2(o[i])
                    if stop_pct is not None:
                        distance = entry_price * float(stop_pct) / 100.0
                        stop_price = entry_price - position * distance
                        target_price = (entry_price + position * float(target_r) * distance
                                        if target_r is not None else np.nan)
                    else:
                        stop_price = np.nan
                        target_price = np.nan
            pending_entry = 0

            # C. Stop, target and max-hold on this bar.
            if position:
                has_stop = not np.isnan(stop_price)
                has_target = not np.isnan(target_price)
                if position == 1:
                    stop_hit = has_stop and lo[i] <= stop_price
                    target_hit = has_target and h[i] >= target_price
                else:
                    stop_hit = has_stop and h[i] >= stop_price
                    target_hit = has_target and lo[i] <= target_price
                if stop_hit:
                    fill = min(o[i], stop_price) if position == 1 else max(o[i], stop_price)
                    close_trade(i, fill, "stop", step)
                elif target_hit:
                    fill = max(o[i], target_price) if position == 1 else min(o[i], target_price)
                    close_trade(i, fill, "target", step)
                elif max_hold is not None and step - entry_step >= int(max_hold) - 1:
                    close_trade(i, c[i], "max_hold", step)

            # D. Square-off on the last bar of the session.
            if step == last_step:
                if position:
                    close_trade(i, c[i], "square_off", step)
                pending_entry = 0
                pending_exit = False
                continue

            # E. Read signals at this bar's close for execution on the next open.
            if position:
                if (position == 1 and exit_long[i]) or (position == -1 and exit_short[i]):
                    pending_exit = True
            elif entry_dir[i] != 0:
                pending_entry = int(entry_dir[i])

        if position:
            raise RuntimeError(f"{name}: position still open after session end; engine invariant broken")

    if not trades:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    return pd.DataFrame(trades, columns=TRADE_COLUMNS)


def assert_no_overnight(trades: pd.DataFrame) -> None:
    """Invariant check used by tests and the pipeline: every trade opens and closes in one session."""
    if trades.empty:
        return
    entry_day = pd.to_datetime(trades["Entry Time"]).dt.date
    exit_day = pd.to_datetime(trades["Exit Time"]).dt.date
    if (entry_day != exit_day).any():
        raise AssertionError("Overnight trade detected")
