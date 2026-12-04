"""Look-ahead safety: indicators computed on a truncated history must match the full history."""

import numpy as np
import pandas as pd
import pytest

from lgi.data.synthetic import make_synthetic_minute_bars
from lgi.data.loader import clean_minute_bars, resample_sessions, DataReport
from lgi.indicators.library import compute_indicators, indicator_columns
from lgi.strategies.dsl import Evaluator, RuleError, parse_rule, validate_ast


@pytest.fixture(scope="module")
def bars():
    minute = make_synthetic_minute_bars(n_days=12, seed=11)
    clean = clean_minute_bars(minute, None, None, DataReport(source="synthetic"))
    return resample_sessions(clean, "5min", "09:15", "15:00")


def test_indicators_do_not_depend_on_future_bars(bars):
    full = compute_indicators(bars)
    cut = len(bars) // 2
    part = compute_indicators(bars.iloc[:cut].reset_index(drop=True))
    numeric = [c for c in indicator_columns() if c in full.columns and c in part.columns]
    assert numeric, "no comparable indicator columns found"
    bad = []
    for col in numeric:
        a = full[col].iloc[:cut].to_numpy(dtype=float)
        b = part[col].to_numpy(dtype=float)
        same = (np.isnan(a) & np.isnan(b)) | np.isclose(a, b, rtol=1e-9, atol=1e-9)
        if not same.all():
            bad.append(col)
    assert bad == [], f"indicators leak future information: {bad}"


def test_no_indicator_is_all_nan_on_usable_history(bars):
    full = compute_indicators(bars)
    empty = [c for c in indicator_columns() if c in full.columns and full[c].isna().all()]
    assert empty == []


def test_rsi_is_neutral_for_flat_prices():
    close = np.full(40, 100.0)
    timestamps = pd.date_range("2024-01-02 09:15", periods=len(close), freq="min")
    bars = pd.DataFrame({
        "timestamp": timestamps, "open": close, "high": close, "low": close,
        "close": close, "volume": np.ones(len(close)),
    })
    rsi = compute_indicators(bars)["RSI_14"].dropna()
    assert not rsi.empty
    assert (rsi == 50.0).all()


def test_mfi_is_100_for_positive_flow_and_50_for_flat_flow():
    timestamps = pd.date_range("2024-01-02 09:15", periods=40, freq="min")
    volume = np.ones(40)
    rising = np.arange(100.0, 140.0)
    up_bars = pd.DataFrame({
        "timestamp": timestamps, "open": rising, "high": rising + 0.5,
        "low": rising - 0.5, "close": rising, "volume": volume,
    })
    flat = np.full(40, 100.0)
    flat_bars = pd.DataFrame({
        "timestamp": timestamps, "open": flat, "high": flat + 0.5,
        "low": flat - 0.5, "close": flat, "volume": volume,
    })
    up_mfi = compute_indicators(up_bars)["MFI_14"].dropna()
    flat_mfi = compute_indicators(flat_bars)["MFI_14"].dropna()
    assert not up_mfi.empty and (up_mfi == 100.0).all()
    assert not flat_mfi.empty and (flat_mfi == 50.0).all()


# ---- DSL -----------------------------------------------------------------
def _frame(a, b):
    return pd.DataFrame({"a": a, "b": b, "close": a, "open": a, "high": a, "low": a, "volume": a})


def test_cross_above_fires_once_on_the_crossing_bar():
    f = _frame([1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0])
    fire = Evaluator(f).evaluate(parse_rule("cross_above(a,b)"))
    assert fire.tolist() == [False, False, True, False]


def test_lag1_shifts_signal_one_bar_later():
    f = _frame([1.0, 2.0, 3.0, 4.0], [2.0, 2.0, 2.0, 2.0])
    fire = Evaluator(f).evaluate(parse_rule("lag1(cross_above(a,b))"))
    assert fire.tolist() == [False, False, False, True]


def test_dsl_rejects_code_injection_and_unknown_series():
    known = ["a", "b"]
    with pytest.raises(RuleError):
        parse_rule("__import__('os').system('echo x')")
    with pytest.raises(RuleError):
        parse_rule("cross_above(a b)")
    errors = validate_ast(parse_rule("cross_above(a,ZZZ_9)"), known)
    assert errors, "unknown series must be reported"


def test_catalogue_rules_all_parse_and_validate():
    from lgi.runtime import Runtime
    from lgi.pipeline import load_config, CATALOGUE
    cfg = load_config(overrides={"data": {"source": "synthetic", "synthetic_days": 5}})
    rt = Runtime(cfg=cfg, catalogue_path=CATALOGUE)
    rt.ensure_catalogue()
    bad = {s.id: s.errors for s in rt.specs if s.status == "eligible" and s.errors}
    assert bad == {}
    assert sum(1 for s in rt.specs if s.eligible) == 179
