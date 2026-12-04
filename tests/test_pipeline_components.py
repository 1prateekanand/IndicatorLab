"""Walk-forward invariants, combination rules, planted-signal search, metrics, storage."""

import math
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import lgi.agents.agent2_optimizer as agent2_optimizer
from lgi.backtest.metrics import objective_details, objective_score, profit_factor, wilson_interval
from lgi.optimization.combine import Component, combine, make_key, validate_candidate, vote_threshold
from lgi.optimization.search import sffs_search
from lgi.storage.store import RunStore
from lgi.validation.walk_forward import assert_folds_valid, build_folds

WF = {"train_months": 6, "test_months": 2, "step_months": 2, "expanding": False, "purge_bars": 10,
      "min_train_bars": 100, "inner_val_frac": 0.25}


def _timestamps():
    return pd.Series(pd.date_range("2020-01-01 09:15", "2022-06-30 15:00", freq="30min"))


def test_folds_are_ordered_purged_and_disjoint():
    ts = _timestamps()
    folds = build_folds(ts, WF)
    assert len(folds) > 3
    assert_folds_valid(folds)
    for f in folds:
        assert f.test_start - f.train_end == WF["purge_bars"]      # purge gap honoured
        assert f.fit_end < f.val_start                             # fit and validation disjoint
        assert f.val_start < f.train_end
        assert f.train_end <= f.test_start < f.test_end
        assert f.train_end - f.train_start >= WF["min_train_bars"]


def test_test_windows_never_overlap_and_cover_forward_time():
    folds = build_folds(_timestamps(), WF)
    for prev, nxt in zip(folds, folds[1:]):
        assert nxt.test_start >= prev.test_end


def test_folds_empty_when_span_too_short():
    short = pd.Series(pd.date_range("2020-01-01", periods=50, freq="30min"))
    assert build_folds(short, WF) == []


def test_invalid_walk_forward_settings_raise():
    with pytest.raises(ValueError):
        build_folds(_timestamps(), {**WF, "train_months": 0})
    with pytest.raises(ValueError):
        build_folds(_timestamps(), {**WF, "inner_val_frac": 1.5})


# ---- combination -------------------------------------------------------------
def _comp(name, ind, entry, exit_l=None, exit_s=None):
    n = len(entry)
    return Component(name, ind, np.asarray(entry, dtype=np.int8),
                     np.asarray(exit_l if exit_l is not None else [0] * n, dtype=bool),
                     np.asarray(exit_s if exit_s is not None else [0] * n, dtype=bool))


def test_vote_conflict_produces_no_trade_and_is_counted():
    a = _comp("A", "X", [1, 0, 0])
    b = _comp("B", "Y", [-1, 0, 0])
    entry, _, _, conflicts = combine([a, b], {"mode": "vote", "vote_threshold": 1, "exit_mode": "any"})
    assert entry[0] == 0
    assert conflicts == 1


def test_vote_threshold_and_fraction():
    assert vote_threshold(3, {"vote_threshold": 2}) == 2
    assert vote_threshold(3, {"vote_fraction": 0.5}) == 2       # ceil(1.5)
    assert vote_threshold(2, {"vote_threshold": 9}) == 2        # capped at k


def test_and_mode_requires_all_components():
    a = _comp("A", "X", [1, 1, 0])
    b = _comp("B", "Y", [1, 0, 0])
    entry, *_ = combine([a, b], {"mode": "and", "exit_mode": "any"})
    assert entry.tolist() == [1, 0, 0]


def test_exit_any_versus_majority():
    a = _comp("A", "X", [0, 0], exit_l=[1, 0])
    b = _comp("B", "Y", [0, 0], exit_l=[0, 0])
    c = _comp("C", "Z", [0, 0], exit_l=[0, 0])
    _, any_l, _, _ = combine([a, b, c], {"mode": "vote", "vote_threshold": 1, "exit_mode": "any"})
    _, maj_l, _, _ = combine([a, b, c], {"mode": "vote", "vote_threshold": 1, "exit_mode": "majority"})
    assert any_l.tolist() == [True, False]
    assert maj_l.tolist() == [False, False]


def test_candidate_validation_one_group_and_no_duplicates():
    group_of = {"X": "A", "Y": "B"}
    assert validate_candidate(make_key([("X", 1)]), group_of, "A") == []
    assert "is not in group A" in validate_candidate(make_key([("Y", 1)]), group_of, "A")[0]
    assert any("duplicate" in e for e in validate_candidate(make_key([("X", 1), ("X", 2)]), group_of, "A"))


# ---- search -----------------------------------------------------------------
def test_search_recovers_planted_signal_and_one_variant_per_indicator():
    pool = {"X": [1, 2, 3], "Y": [1, 2], "Z": [1, 2]}

    def evaluate(key, min_pf):
        has_planted = ("X", 2) in key
        fit = (1.0 if has_planted else 0.2) + 0.01 * len(key)
        val = (1.0 if has_planted else 0.1)
        return {"fit": fit, "val": val, "fit_trades": 50, "val_trades": 40}

    cfg = {"max_features": None}
    res = sffs_search(pool, evaluate, cfg, min_gain=0.0, patience=3, max_iters=10,
                      max_evals=500, max_features=None)
    assert res.selected is not None
    assert ("X", 2) in res.selected
    inds = [i for i, _ in res.selected]
    assert len(inds) == len(set(inds))
    assert res.selected_val > 0


def test_search_reports_no_selection_when_validation_not_positive():
    pool = {"X": [1], "Y": [1]}
    res = sffs_search(pool, lambda k, m: {"fit": 1.0, "val": -1.0, "fit_trades": 40, "val_trades": 40},
                      {}, min_gain=0.0, patience=2, max_iters=3, max_evals=50, max_features=None)
    assert res.selected is None
    assert res.stop_reason == "no_positive_validation"


def test_single_indicator_never_wins_even_with_best_validation():
    pool = {"X": [1, 2], "Y": [1, 2]}

    def evaluate(key, min_pf):
        # A lone indicator gets the best validation score, but only pairs are allowed as the final choice.
        if len(key) == 1:
            return {"fit": 2.0, "val": 10.0, "fit_trades": 50, "val_trades": 50}
        return {"fit": 1.0, "val": 0.5, "fit_trades": 50, "val_trades": 50}

    res = sffs_search(pool, evaluate, {}, min_gain=0.0, patience=3, max_iters=5,
                      max_evals=200, max_features=None)
    assert res.selected is not None
    assert len(res.selected) >= 2
    assert res.stop_reason in ("patience", "max_iters", "no_candidates_left", "max_features_reached")


def test_only_single_indicator_subsets_yield_no_selection():
    res = sffs_search({"X": [1, 2]}, lambda k, m: {"fit": 1.0, "val": 5.0, "fit_trades": 50, "val_trades": 50},
                      {}, min_gain=0.0, patience=2, max_iters=3, max_evals=50, max_features=None)
    assert res.selected is None
    assert res.stop_reason == "fewer_indicators_than_minimum_combination"


def test_max_features_below_two_is_a_configuration_error():
    import pytest as _pt
    with _pt.raises(ValueError):
        sffs_search({"X": [1], "Y": [1]}, lambda k, m: {"fit": 1.0, "val": 1.0, "fit_trades": 40, "val_trades": 40},
                    {}, min_gain=0.0, patience=2, max_iters=2, max_evals=10, max_features=1)


def test_combined_rows_report_members_and_out_of_sample_metrics():
    from lgi.reporting.report import COMBINED_COLUMNS, build_combined_rows
    rec = {
        "group": "A", "fold": 2, "status": "SELECTED", "members": ["ADX#1", "EMA20#3"],
        "selected_val": 0.8, "selected_fit": 1.1, "stop_reason": "patience",
        "fold_window": {"train_start_time": "t0", "train_end_time": "t1",
                        "test_start_time": "t2", "test_end_time": "t3"},
        "test": {"Win Rate": 0.55, "Profit Factor": 1.4, "Net P&L (points)": 120.5,
                 "Total Trades": 40, "Max Drawdown (points)": 30.0, "objective": 1.2},
        "test_trades_path": "x.csv",
    }
    empty = {"group": "A", "fold": 3, "status": "NO_POSITIVE_VALIDATION", "members": [], "test": None}
    rows = build_combined_rows([empty, rec])   # sorted by fold: fold 2 first, fold 3 second
    assert list(rows[0].keys()) == COMBINED_COLUMNS
    assert rows[0]["Selected Members"] == "ADX#1 + EMA20#3"
    assert rows[0]["Indicator Count"] == 2
    assert rows[0]["Combined Win Rate"] == 0.55
    assert rows[0]["Net P&L (points)"] == 120.5
    assert rows[1]["Selected Members"] == "" and rows[1]["Combined Win Rate"] is None


def test_search_respects_eval_budget():
    pool = {f"I{i}": [1, 2, 3] for i in range(8)}
    res = sffs_search(pool, lambda k, m: {"fit": len(k) * 0.1, "val": 0.5, "fit_trades": 40, "val_trades": 40},
                      {}, min_gain=0.0, patience=50, max_iters=50, max_evals=40, max_features=None)
    assert res.evaluations <= 40 + 24   # one batch may finish after the budget check


# ---- metrics -----------------------------------------------------------------
def test_profit_factor_edge_cases():
    assert math.isnan(profit_factor(np.array([])))
    assert profit_factor(np.array([2.0, -1.0])) == pytest.approx(2.0)
    assert profit_factor(np.array([2.0, 1.0])) == float("inf")
    assert math.isnan(profit_factor(np.array([0.0, 0.0])))


def test_wilson_interval_bounds_and_empty():
    lo, hi = wilson_interval(50, 100)
    assert 0 < lo < 0.5 < hi < 1
    assert all(math.isnan(x) for x in wilson_interval(0, 0))


def test_objective_floors_thin_samples():
    cfg = {"objective": {"min_trades": 30, "pf_cap": 10.0, "shrink_k": 30,
                         "complexity_penalty": 0.001, "drawdown_weight": 0.1}}
    stats = {"Total Trades": 10, "Profit Factor": 5.0, "Gross Profit (points)": 100.0,
             "Max Drawdown (points)": 0.0, "Wilson 95% Lower": 0.6, "Wilson 95% Upper": 0.7}
    assert objective_details(stats, cfg, 1)["status"] == "INSUFFICIENT_TRADES"
    assert objective_score(stats, cfg, 1)[0] == float("-inf")
    stats["Total Trades"] = 200
    assert objective_details(stats, cfg, 1)["status"] == "OK"
    score, pf = objective_score(stats, cfg, 1)
    assert math.isfinite(score) and pf == 5.0


CFG_OBJ = {"objective": {"min_trades": 30, "pf_cap": 10.0, "shrink_k": 30,
                         "complexity_penalty": 0.001, "drawdown_weight": 0.1}}


def _stats(n, pf, dd=0.0, gp=100.0, lo=0.60, hi=0.70, failing=0):
    return {"Total Trades": n, "Profit Factor": pf, "Gross Profit (points)": gp,
            "Max Drawdown (points)": dd, "Wilson 95% Lower": lo, "Wilson 95% Upper": hi,
            "Failing Regimes": failing}


def test_objective_prunes_before_scoring_when_pf_cannot_beat_min_pf():
    score, pf = objective_score(_stats(200, 1.2), CFG_OBJ, 2, min_pf=1.5)
    assert score == float("-inf")
    assert pf == 1.2                       # raw PF still returned for ranking
    assert objective_details(_stats(200, 1.2), CFG_OBJ, 2, min_pf=1.5)["status"] == "PRUNED_PF"


def test_objective_passes_when_pf_strictly_beats_min_pf():
    score, pf = objective_score(_stats(200, 1.8), CFG_OBJ, 2, min_pf=1.5)
    assert math.isfinite(score) and pf == 1.8


def test_objective_trade_floor_returns_neg_inf_and_raw_pf():
    score, pf = objective_score(_stats(10, 3.0), CFG_OBJ, 2)
    assert score == float("-inf") and pf == 3.0


def test_objective_nan_pf_is_safe_and_never_ranks():
    score, pf = objective_score(_stats(200, float("nan")), CFG_OBJ, 2, min_pf=-math.inf)
    assert score == float("-inf")
    assert math.isnan(pf)


def test_objective_infinite_pf_passes_gate_with_cap():
    score, pf = objective_score(_stats(200, float("inf")), CFG_OBJ, 2, min_pf=5.0)
    assert math.isfinite(score) and pf == float("inf")


def test_drawdown_and_complexity_penalties_still_apply():
    base, _ = objective_score(_stats(200, 2.0, dd=0.0), CFG_OBJ, 1)
    with_dd, _ = objective_score(_stats(200, 2.0, dd=50.0), CFG_OBJ, 1)
    more_inds, _ = objective_score(_stats(200, 2.0, dd=0.0), CFG_OBJ, 5)
    assert with_dd < base and more_inds < base


def test_dual_gate_patience_ignores_score_gain_without_pf_gain():
    # Score rises each iteration but raw PF is flat after the first improvement: patience must stop it.
    pool = {"A": [1], "B": [1], "C": [1], "D": [1], "E": [1], "F": [1]}

    def evaluate(key, min_pf):
        return {"fit": float(len(key)), "fit_pf": 1.5, "val": 1.0,
                "fit_trades": 50, "val_trades": 50, "pruned": False}

    res = sffs_search(pool, evaluate, {}, min_gain=0.0, patience=2, max_iters=20,
                      max_evals=500, max_features=None)
    assert res.stop_reason == "patience"
    assert res.iterations == 3             # one improvement, then two iterations without a PF gain
    assert res.best_pf == 1.5


def test_pf_gate_requires_both_metrics_to_improve_best_subset():
    pool = {"A": [1], "B": [1], "C": [1]}

    def evaluate(key, min_pf):
        # Score and PF both rise with subset size -> every iteration is an improvement.
        return {"fit": float(len(key)), "fit_pf": 1.0 + 0.1 * len(key), "val": 1.0,
                "fit_trades": 50, "val_trades": 50, "pruned": False}

    res = sffs_search(pool, evaluate, {}, min_gain=0.0, patience=5, max_iters=10,
                      max_evals=200, max_features=None)
    assert res.best_subset is not None and len(res.best_subset) == 3
    assert res.best_pf == pytest.approx(1.3)


def test_each_subset_is_evaluated_at_most_once_and_memo_hits_reported():
    pool = {"A": [1, 2], "B": [1, 2], "C": [1, 2]}
    seen = []

    def evaluate(key, min_pf):
        seen.append(frozenset(key))
        return {"fit": float(len(key)) + 0.01 * sum(v for _, v in key), "fit_pf": 1.0 + 0.05 * len(key),
                "val": 1.0, "fit_trades": 50, "val_trades": 50, "pruned": False}

    res = sffs_search(pool, evaluate, {}, min_gain=0.0, patience=10, max_iters=20,
                      max_evals=10_000, max_features=None)
    assert len(seen) == len(set(seen)), "a subset was re-evaluated"
    assert res.evaluations == len(seen)
    assert res.memo_hits >= 0


def test_pruned_candidates_are_counted_and_never_selected_as_size_best():
    pool = {"A": [1], "B": [1], "C": [1]}

    def evaluate(key, min_pf):
        if min_pf > -math.inf and len(key) >= 2:
            return {"fit": float("-inf"), "fit_pf": 0.5, "val": float("-inf"), "fit_trades": 50,
                    "val_trades": None, "pruned": True}
        return {"fit": float(len(key)), "fit_pf": 1.0 + 0.1 * len(key), "val": 1.0,
                "fit_trades": 50, "val_trades": 50, "pruned": False}

    res = sffs_search(pool, evaluate, {}, min_gain=0.0, patience=5, max_iters=10,
                      max_evals=200, max_features=None)
    assert res.pruned >= 1
    assert all(c["size"] < 2 or math.isfinite(c["fit"]) for c in res.size_candidates)


# ---- storage -----------------------------------------------------------------
def test_store_roundtrip_and_fold_idempotence(tmp_path):
    store = RunStore(str(tmp_path / "exp.sqlite"), str(tmp_path / "run"), "r1")
    store.register_run("fp", "cfg.yaml", "synthetic")
    store.save_individual([{"Strategy": "ADX_1", "Total Trades": 5}])
    assert store.load_individual()[0]["Strategy"] == "ADX_1"
    assert not store.has_fold("A", 1)
    store.save_fold({"group": "A", "fold": 1, "status": "SELECTED"})
    store.save_fold({"group": "A", "fold": 1, "status": "SELECTED"})   # re-save must not duplicate
    assert store.has_fold("A", 1)
    assert len(store.load_folds("A")) == 1
    assert store.run_metadata()["fingerprint"] == "fp"
    store.close()


def test_summarise_group_recomputes_oos_balance_chain(tmp_path, monkeypatch):
    trades = pd.DataFrame({
        "Entry Time": ["2024-01-02 11:00", "2024-01-02 10:00"],
        "Trade P&L (INR)": [-3.0, 10.0],
        "Balance Before (INR)": [5000.0, 4000.0],
        "Balance After (INR)": [4997.0, 4010.0],
    })
    trades_path = tmp_path / "oos_trades.csv"
    trades.to_csv(trades_path, index=False)
    observed = {}

    def capture_statistics(frame, cfg):
        observed["trades"] = frame.copy()
        return {"Total Trades": len(frame)}

    monkeypatch.setattr(agent2_optimizer, "trade_statistics", capture_statistics)
    monkeypatch.setattr(agent2_optimizer, "objective_details", lambda *args, **kwargs: {"pf_capped": 1.0})
    rt = SimpleNamespace(cfg={"costs": {"initial_balance": 10000.0}})
    agent2_optimizer.summarise_group(
        rt, "A", [{"test": {"Total Trades": 2}, "test_trades_path": str(trades_path)}],
    )

    combined = observed["trades"]
    assert combined["Balance Before (INR)"].tolist() == [10000.0, 10010.0]
    assert combined["Balance After (INR)"].tolist() == [10010.0, 10007.0]
