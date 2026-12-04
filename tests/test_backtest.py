"""Hand-computed backtest cases for the shared engine."""

import copy

import numpy as np
import pandas as pd
import pytest

from lgi.backtest.engine import assert_no_overnight, run_backtest

CFG = {
    "costs": {"initial_balance": 10000, "rupees_per_point": 1, "cost_points_per_trade": 1.5},
    "backtest": {"stop_loss_pct": None, "target_r_multiple": None, "max_hold_bars": None,
                 "trade_direction": "both"},
}


def make_bars(opens, highs=None, lows=None, closes=None, sessions=None):
    n = len(opens)
    opens = np.asarray(opens, dtype=float)
    highs = np.asarray(highs if highs is not None else opens + 0.5, dtype=float)
    lows = np.asarray(lows if lows is not None else opens - 0.5, dtype=float)
    closes = np.asarray(closes if closes is not None else opens, dtype=float)
    ts = pd.date_range("2024-01-02 09:15", periods=n, freq="5min")
    sess = sessions if sessions is not None else ["2024-01-02"] * n
    return pd.DataFrame({
        "timestamp": ts, "bar_end": ts + pd.Timedelta(minutes=5), "session": sess,
        "open": opens, "high": highs, "low": lows, "close": closes,
    })


def zeros(n):
    return np.zeros(n, dtype=np.int8), np.zeros(n, dtype=bool), np.zeros(n, dtype=bool)


def cfg_with(**bt):
    c = copy.deepcopy(CFG)
    c["backtest"].update(bt)
    return c


def test_next_open_fill_and_strategy_exit_with_costs():
    opens = [100, 101, 102, 103, 110, 111]
    bars = make_bars(opens)
    entry, el, es = zeros(6)
    entry[1] = 1          # signal at close of bar 1 -> fill at open of bar 2
    el[3] = True          # exit signal at close of bar 3 -> fill at open of bar 4
    t = run_backtest(bars, entry, el, es, CFG, "t")
    assert len(t) == 1
    row = t.iloc[0]
    assert row["Entry Price"] == 102
    assert row["Exit Price"] == 110
    assert row["Gross P&L (points)"] == 8
    assert row["Net P&L (points)"] == pytest.approx(6.5)
    assert row["Trade P&L (INR)"] == pytest.approx(6.5)
    assert row["Balance After (INR)"] == pytest.approx(10006.5)
    assert row["Exit Reason"] == "strategy_exit"
    assert row["Side"] == "LONG"


def test_signal_on_last_bar_of_session_never_enters():
    bars = make_bars([100] * 4)
    entry, el, es = zeros(4)
    entry[3] = 1
    assert run_backtest(bars, entry, el, es, CFG, "t").empty


def test_stop_loss_fills_at_stop_price_intrabar():
    bars = make_bars([100, 100, 100, 100, 100, 100],
                     highs=[100.5] * 6, lows=[99.5, 99.5, 99.5, 98.5, 99.5, 99.5],
                     closes=[100] * 6)
    entry, el, es = zeros(6)
    entry[1] = 1                       # fill at open of bar 2 = 100
    cfg = cfg_with(stop_loss_pct=1.0)  # stop distance 1.0 -> stop at 99
    t = run_backtest(bars, entry, el, es, cfg, "t")
    assert t.iloc[0]["Exit Reason"] == "stop"
    assert t.iloc[0]["Exit Price"] == 99
    assert t.iloc[0]["Net P&L (points)"] == pytest.approx(-2.5)


def test_stop_gap_fills_at_open_when_open_is_below_stop():
    bars = make_bars([100, 100, 100, 97, 97, 97],
                     highs=[100.5] * 6, lows=[99.5, 99.5, 99.5, 96.5, 96.5, 96.5],
                     closes=[100, 100, 100, 97, 97, 97])
    entry, el, es = zeros(6)
    entry[1] = 1
    t = run_backtest(bars, entry, el, es, cfg_with(stop_loss_pct=1.0), "t")
    assert t.iloc[0]["Exit Reason"] == "stop"
    assert t.iloc[0]["Exit Price"] == 97     # worse than the stop: fill at the open


def test_target_hit_at_r_multiple():
    bars = make_bars([100, 100, 100, 100, 100, 100],
                     highs=[100.5, 100.5, 100.5, 103, 100.5, 100.5],
                     lows=[99.5] * 6, closes=[100] * 6)
    entry, el, es = zeros(6)
    entry[1] = 1
    cfg = cfg_with(stop_loss_pct=1.0, target_r_multiple=2.0)   # target at 102
    t = run_backtest(bars, entry, el, es, cfg, "t")
    assert t.iloc[0]["Exit Reason"] == "target"
    assert t.iloc[0]["Exit Price"] == 102
    assert t.iloc[0]["Net P&L (points)"] == pytest.approx(0.5)


def test_square_off_at_last_bar_close_of_session():
    opens = [100, 100, 100, 100, 100, 100]
    closes = [100, 100, 100, 100, 100, 107]
    bars = make_bars(opens, closes=closes)
    entry, el, es = zeros(6)
    entry[1] = 1
    t = run_backtest(bars, entry, el, es, CFG, "t")
    assert t.iloc[0]["Exit Reason"] == "square_off"
    assert t.iloc[0]["Exit Price"] == 107
    assert_no_overnight(t)


def test_max_hold_exits_at_close():
    opens = [100] * 8
    closes = [100, 100, 100, 104, 100, 100, 100, 100]
    bars = make_bars(opens, closes=closes)
    entry, el, es = zeros(8)
    entry[1] = 1                      # fill at open of bar 2 (step 2)
    t = run_backtest(bars, entry, el, es, cfg_with(max_hold_bars=2), "t")
    assert t.iloc[0]["Exit Reason"] == "max_hold"
    assert t.iloc[0]["Exit Time"] == bars["timestamp"].iloc[3]
    assert t.iloc[0]["Exit Price"] == 104


def test_max_hold_60_includes_entry_bar():
    bars = make_bars([100] * 65)
    entry, el, es = zeros(65)
    entry[0] = 1                       # fill at open of bar 1
    t = run_backtest(bars, entry, el, es, cfg_with(max_hold_bars=60), "t")
    assert t.iloc[0]["Exit Reason"] == "max_hold"
    assert t.iloc[0]["Exit Time"] == bars["timestamp"].iloc[60]


def test_max_hold_must_be_at_least_one():
    bars = make_bars([100, 100])
    entry, el, es = zeros(2)
    with pytest.raises(ValueError, match="max_hold_bars must be >= 1"):
        run_backtest(bars, entry, el, es, cfg_with(max_hold_bars=0), "t")


@pytest.mark.parametrize(
    ("exit_type", "expected_reason", "expected_index"),
    [
        ("strategy", "strategy_exit", 2),
        ("stop", "stop", 2),
        ("target", "target", 2),
        ("max_hold", "max_hold", 2),
        ("square_off", "square_off", 5),
    ],
)
def test_exit_times_identify_the_execution_bar(exit_type, expected_reason, expected_index):
    bars = make_bars([100] * 6)
    entry, exit_long, exit_short = zeros(6)
    entry[0] = 1
    cfg = CFG
    if exit_type == "strategy":
        exit_long[1] = True
    elif exit_type == "stop":
        bars.loc[2, "low"] = 98.5
        cfg = cfg_with(stop_loss_pct=1.0)
    elif exit_type == "target":
        bars.loc[2, "high"] = 102.5
        cfg = cfg_with(stop_loss_pct=1.0, target_r_multiple=2.0)
    elif exit_type == "max_hold":
        cfg = cfg_with(max_hold_bars=2)

    trades = run_backtest(bars, entry, exit_long, exit_short, cfg, "t")
    assert trades.iloc[0]["Exit Reason"] == expected_reason
    assert trades.iloc[0]["Exit Time"] == bars["timestamp"].iloc[expected_index]


def test_long_only_ignores_short_signals():
    bars = make_bars([100] * 6)
    entry, el, es = zeros(6)
    entry[1] = -1
    assert run_backtest(bars, entry, el, es, cfg_with(trade_direction="long"), "t").empty


def test_sessions_are_isolated_and_no_overnight_positions():
    sess = ["d1"] * 3 + ["d2"] * 3
    bars = make_bars([100] * 6, sessions=sess)
    entry, el, es = zeros(6)
    entry[1] = 1               # fills in d1 at bar 2, square-off at d1 last bar
    t = run_backtest(bars, entry, el, es, CFG, "t")
    assert len(t) == 1
    assert t.iloc[0]["Exit Reason"] == "square_off"
    assert_no_overnight(t)


def test_engine_rejects_mismatched_signal_lengths():
    bars = make_bars([100] * 4)
    with pytest.raises(ValueError):
        run_backtest(bars, np.zeros(3, dtype=np.int8), np.zeros(4, bool), np.zeros(4, bool), CFG, "t")
