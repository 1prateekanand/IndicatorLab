"""Weighted entry/exit thresholds, correlation exclusion in SFFS, Wilson and regime objective gates,
and causal regime tagging."""

import math

import numpy as np
import pandas as pd
import pytest

from lgi.backtest.metrics import objective_details, objective_score, shrunk_profit_factor, trade_statistics
from lgi.backtest.regimes import compute_regime_flags, tag_trades
from lgi.optimization.combine import Component, combine, resolve_weights
from lgi.optimization.search import sffs_search

OBJ = {"min_trades": 30, "pf_cap": 10.0, "shrink_k": 30, "complexity_penalty": 0.001,
       "drawdown_weight": 0.1, "min_wilson_lower": 0.40, "wilson_width_weight": 0.15,
       "regime_penalty": 0.10, "max_failing_regimes": 1, "regime_min_trades": 5,
       "regime_atr_window": 50}
CFG = {"objective": OBJ}
WCOMBO = {"mode": "weighted", "buy_threshold": 0.30, "sell_threshold": -0.30,
          "exit_mode": "weighted", "exit_threshold": 0.50, "weights": {}}


def _comp(name, ind, entry, exit_l=None, exit_s=None, weight=None):
    n = len(entry)
    return Component(name, ind, np.asarray(entry, dtype=np.int8),
                     np.asarray(exit_l if exit_l is not None else [0] * n, dtype=bool),
                     np.asarray(exit_s if exit_s is not None else [0] * n, dtype=bool), weight=weight)


# ---- (a) weighted entry and exit thresholds ---------------------------------------------------
def test_weighted_entry_triggers_at_buy_and_sell_thresholds():
    # Equal weights 0.5 / 0.5. Bar 0: 0.5 >= 0.3 -> long. Bar 1: 0.5 - 0.5 = 0 -> none.
    # Bar 2: 0.5 * -1 + 0 = -0.5 <= -0.3 -> short. Bar 3: all zero -> none.
    a = _comp("A", "X", [1, 1, -1, 0], weight=0.5)
    b = _comp("B", "Y", [0, -1, 0, 0], weight=0.5)
    entry, _, _, conflicts = combine([a, b], WCOMBO)
    assert entry.tolist() == [1, 0, -1, 0]
    assert conflicts == 0


def test_weighted_entry_respects_exact_threshold_boundaries():
    # Weights 0.3 / 0.7. A single long vote scores 0.3 (exactly buy_threshold) and fires.
    a = _comp("A", "X", [1], weight=0.3)
    b = _comp("B", "Y", [0], weight=0.7)
    entry, *_ = combine([a, b], WCOMBO)
    assert entry.tolist() == [1]
    # A single short vote with weight 0.2 scores -0.2, which is above sell_threshold -0.3: no trade.
    c = _comp("C", "X", [-1], weight=0.2)
    d = _comp("D", "Y", [0], weight=0.8)
    entry2, *_ = combine([c, d], WCOMBO)
    assert entry2.tolist() == [0]


def test_weighted_exit_triggers_at_exit_threshold():
    a = _comp("A", "X", [0, 0, 0], exit_l=[1, 1, 0], weight=0.6)
    b = _comp("B", "Y", [0, 0, 0], exit_l=[0, 1, 0], weight=0.4)
    _, exit_l, exit_s, _ = combine([a, b], WCOMBO)
    assert exit_l.tolist() == [True, True, False]   # bar0 0.6 >= 0.5; bar1 1.0; bar2 0
    assert exit_s.tolist() == [False, False, False]


def test_weighted_exit_below_threshold_does_not_fire():
    a = _comp("A", "X", [0], exit_l=[1], weight=0.4)
    b = _comp("B", "Y", [0], exit_l=[0], weight=0.6)
    _, exit_l, _, _ = combine([a, b], WCOMBO)
    assert exit_l.tolist() == [False]              # 0.4 < 0.5


def test_weights_normalise_and_zero_sum_falls_back_to_equal():
    a = _comp("A", "X", [0], weight=2.0)
    b = _comp("B", "Y", [0], weight=6.0)
    assert np.allclose(resolve_weights([a, b], WCOMBO), [0.25, 0.75])
    z1 = _comp("Z1", "X", [0], weight=0.0)
    z2 = _comp("Z2", "Y", [0], weight=0.0)
    assert np.allclose(resolve_weights([z1, z2], WCOMBO), [0.5, 0.5])


def test_configured_weight_overrides_fit_derived_weight():
    a = _comp("A", "X", [1], weight=0.9)           # fit-derived weight, overridden below
    b = _comp("B", "Y", [0], weight=0.1)
    cfg = {**WCOMBO, "weights": {"X": 0.2}}
    w = resolve_weights([a, b], cfg)
    assert np.allclose(w, [0.2 / 0.3, 0.1 / 0.3])


def test_buy_threshold_must_exceed_sell_threshold():
    a = _comp("A", "X", [0])
    with pytest.raises(ValueError):
        combine([a], {**WCOMBO, "buy_threshold": -0.1, "sell_threshold": 0.1})


# ---- (b) correlated pairs are excluded from SFFS ----------------------------------------------
def test_sffs_never_pairs_members_with_abs_correlation_above_limit():
    pool = {"X": [1, 2], "Y": [1, 2], "Z": [1]}
    seen = []

    def evaluate(key, min_pf):
        seen.append(key)
        # Each member adds a little; the pair X#1 + Y#1 is the highest scoring pair.
        fit = 0.2 * len(key) + (0.5 if {("X", 1), ("Y", 1)} <= set(key) else 0.0)
        return {"fit": fit, "fit_pf": 1.0 + fit, "val": 1.0, "fit_trades": 50, "val_trades": 50, "pruned": False}

    def correlation(a, b):
        # X#1 and Y#1 are almost identical signals (|rho| 0.95); everything else is uncorrelated.
        return 0.95 if {a, b} == {("X", 1), ("Y", 1)} else 0.1

    res = sffs_search(pool, evaluate, {}, min_gain=0.0, patience=5, max_iters=8, max_evals=500,
                      max_features=None, correlation=correlation, max_correlation=0.70)
    for key in seen:
        assert not {("X", 1), ("Y", 1)} <= set(key), f"correlated pair evaluated: {key}"
    if res.selected is not None:
        assert not {("X", 1), ("Y", 1)} <= set(res.selected)
    assert res.correlation_skips > 0


def test_sffs_treats_nan_correlation_as_uncorrelated_and_allows_pair():
    pool = {"X": [1], "Y": [1]}

    def evaluate(key, min_pf):
        return {"fit": float(len(key)), "fit_pf": 1.0 + len(key), "val": 1.0,
                "fit_trades": 50, "val_trades": 50, "pruned": False}

    res = sffs_search(pool, evaluate, {}, min_gain=0.0, patience=5, max_iters=5, max_evals=100,
                      max_features=None, correlation=lambda a, b: float("nan"), max_correlation=0.70)
    assert res.selected is not None and len(res.selected) == 2
    assert res.correlation_skips == 0


def test_max_correlation_must_be_in_unit_interval():
    with pytest.raises(ValueError):
        sffs_search({"X": [1], "Y": [1]}, lambda k, m: {"fit": 1.0, "val": 1.0, "fit_pf": 1.0,
                                                       "fit_trades": 50, "val_trades": 50},
                    {}, min_gain=0.0, patience=2, max_iters=2, max_evals=10, max_features=None,
                    correlation=lambda a, b: 0.0, max_correlation=1.5)


# ---- (c) Wilson lower bound and regime penalties ----------------------------------------------
def test_wilson_lower_below_minimum_is_rejected():
    score, pf = objective_score(_stats_wilson(lo=0.35, hi=0.60), CFG, 2)
    assert score == float("-inf") and pf == 1.5
    assert objective_details(_stats_wilson(lo=0.35, hi=0.60), CFG, 2)["status"] == "LOW_WILSON_LOWER"


def test_missing_or_nan_wilson_fails_closed():
    stats = _stats_wilson(lo=float("nan"), hi=float("nan"))
    assert objective_details(stats, CFG, 2)["status"] == "LOW_WILSON_LOWER"
    no_keys = {"Total Trades": 200, "Profit Factor": 1.5, "Gross Profit (points)": 100.0,
               "Max Drawdown (points)": 0.0}
    assert objective_details(no_keys, CFG, 2)["status"] == "LOW_WILSON_LOWER"


def test_tighter_wilson_interval_ranks_higher():
    wide, _ = objective_score(_stats_wilson(lo=0.45, hi=0.75), CFG, 2)
    tight, _ = objective_score(_stats_wilson(lo=0.45, hi=0.55), CFG, 2)
    assert tight > wide
    expected_gap = OBJ["wilson_width_weight"] * (0.30 - 0.10)
    assert math.isclose(tight - wide, expected_gap, rel_tol=1e-9)


def test_regime_penalty_applies_only_above_allowance():
    # max_failing_regimes = 1: one failing regime is within the allowance (no penalty);
    # two failing regimes exceed it, so the penalty is regime_penalty * count = 0.10 * 2.
    within, _ = objective_score(_stats_wilson(failing=1), CFG, 2)
    beyond, _ = objective_score(_stats_wilson(failing=2), CFG, 2)
    assert objective_details(_stats_wilson(failing=1), CFG, 2)["failing_regimes"] == 1
    assert math.isclose(within - beyond, OBJ["regime_penalty"] * 2, rel_tol=1e-9)
    clean, _ = objective_score(_stats_wilson(failing=0), CFG, 2)
    assert math.isclose(clean, within, rel_tol=1e-9)


def test_regime_counts_and_pf_are_reported_per_regime():
    cfg = {"costs": {"initial_balance": 10000}, "objective": OBJ}
    trades = _trades([10, 10, 10, 10, 10, -5, -5, -5, -5, -5, 3])
    trades["regime_trending"] = [True] * 10 + [False]
    trades["regime_sideways"] = [False] * 5 + [True] * 6
    trades["regime_volatile"] = [False] * 11
    stats = trade_statistics(trades, cfg)
    # trending: 5 wins of +10 and 5 losses of -5 -> PF = 50 / 25 = 2.0, n = 10 (active)
    assert stats["Regime trending Trades"] == 10
    assert math.isclose(stats["Regime trending PF"], 2.0)
    # sideways: 5 losses of -5 and one +3 -> 3 / 25 = 0.12 PF, n = 6 (active and failing)
    assert stats["Regime sideways Trades"] == 6
    assert stats["Failing Regimes"] == 1
    # volatile has no trades: not active, not failing
    assert stats["Regime volatile Trades"] == 0


def test_regime_below_min_trades_is_not_active():
    cfg = {"costs": {"initial_balance": 10000}, "objective": OBJ}
    trades = _trades([-5, -5, -5])
    trades["regime_trending"] = [True, True, True]
    trades["regime_sideways"] = [False] * 3
    trades["regime_volatile"] = [False] * 3
    assert trade_statistics(trades, cfg)["Failing Regimes"] == 0


# ---- causal regime tagging --------------------------------------------------------------------
def test_regime_flags_are_causal_under_truncation():
    rng = np.random.default_rng(3)
    n = 400
    frame = pd.DataFrame({"ADX_14": rng.uniform(0, 50, n), "CHOP_14": rng.uniform(30, 80, n),
                          "ATRP_14": rng.uniform(0.01, 0.2, n)})
    full = compute_regime_flags(frame, OBJ)
    cut = 250
    part = compute_regime_flags(frame.iloc[:cut].reset_index(drop=True), OBJ)
    assert full.iloc[:cut].reset_index(drop=True).equals(part)


def test_missing_regime_columns_yield_false_flags():
    frame = pd.DataFrame({"close": [1.0, 2.0, 3.0]})
    flags = compute_regime_flags(frame, OBJ)
    assert not flags.values.any()


def test_tag_trades_uses_flag_at_entry_bar():
    ts = pd.date_range("2024-01-02 09:15", periods=4, freq="5min")
    flags = pd.DataFrame({"trending": [False, True, False, True],
                          "sideways": [False] * 4, "volatile": [False, False, True, False]})
    trades = pd.DataFrame({"Entry Time": [ts[1], ts[2]], "Net P&L (points)": [1.0, -1.0]})
    tagged = tag_trades(trades, ts, flags)
    assert tagged["regime_trending"].tolist() == [True, False]
    assert tagged["regime_volatile"].tolist() == [False, True]


def test_shrunk_profit_factor_helper():
    assert math.isnan(shrunk_profit_factor({"Total Trades": 0, "Profit Factor": float("nan")}, OBJ))
    val = shrunk_profit_factor({"Total Trades": 30, "Profit Factor": 3.0}, OBJ)
    assert math.isclose(val, 1.0 + 2.0 * 30 / 60)


# ---- helpers ----------------------------------------------------------------------------------
def _stats_wilson(lo=0.60, hi=0.70, failing=0):
    return {"Total Trades": 200, "Profit Factor": 1.5, "Gross Profit (points)": 100.0,
            "Max Drawdown (points)": 0.0, "Wilson 95% Lower": lo, "Wilson 95% Upper": hi,
            "Failing Regimes": failing}


def _trades(net):
    balance = [10000 + sum(net[: i + 1]) for i in range(len(net))]
    return pd.DataFrame({"Net P&L (points)": [float(x) for x in net],
                         "Balance After (INR)": [float(b) for b in balance]})
