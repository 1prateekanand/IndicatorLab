"""Trade statistics, Wilson intervals and the Agent 2 Profit-Factor objective.

Two separate concepts live here and must not be mixed:
  * Reporting statistics (win rate, Wilson bounds, profit factor, drawdown, expectancy).
  * The optimisation objective used by Agent 2 (``objective_score``). It is based on
    capped and shrunk Profit Factor, with a trade-count floor, a complexity penalty and
    a drawdown penalty. It is independent of any feature-selection statistic.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

NEG_INF = float("-inf")


def wilson_interval(wins: int, n: int, z: float = 1.96) -> tuple:
    """Wilson score interval for a binomial proportion. Returns (nan, nan) when n == 0."""
    if n <= 0:
        return float("nan"), float("nan")
    p = wins / n
    z2 = z * z
    denom = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return (centre - margin) / denom, (centre + margin) / denom


def profit_factor(net_points: np.ndarray) -> float:
    """Gross profit / gross loss.

    Returns nan when there are no trades, inf when there is profit but no loss, and nan
    when there is neither profit nor loss (an undefined factor, never a superior strategy).
    """
    net = np.asarray(net_points, dtype=float)
    if net.size == 0:
        return float("nan")
    gp = float(net[net > 0].sum())
    gl = float(-net[net < 0].sum())
    if gl > 0:
        return gp / gl
    return float("inf") if gp > 0 else float("nan")


def max_drawdown(net_points: np.ndarray) -> float:
    """Largest peak-to-trough fall of the cumulative net-point curve (non-negative)."""
    if len(net_points) == 0:
        return 0.0
    equity = np.cumsum(np.asarray(net_points, dtype=float))
    peak = np.maximum.accumulate(np.concatenate([[0.0], equity]))[1:]
    return float(np.max(peak - equity))


REGIME_MIN_TRADES_DEFAULT = 5


def _regime_stats(trades: pd.DataFrame, cfg: Dict) -> Dict[str, float]:
    """Per-regime trade counts and profit factors, plus the count of active regimes with PF < 1.

    A regime is active when it has at least ``objective.regime_min_trades`` tagged trades (default 5).
    Trades carry ``regime_<name>`` flags from ``lgi.backtest.regimes.tag_trades``. Without flags the
    regime fields are NaN / 0, so an untagged trade set can never be penalised.
    """
    from lgi.backtest.regimes import REGIME_NAMES
    min_n = int(cfg.get("objective", {}).get("regime_min_trades", REGIME_MIN_TRADES_DEFAULT))
    out: Dict[str, float] = {}
    failing = 0
    net = trades["Net P&L (points)"].to_numpy(dtype=float) if not trades.empty else np.array([])
    for name in REGIME_NAMES:
        col = f"regime_{name}"
        if col in trades and not trades.empty:
            mask = trades[col].to_numpy(dtype=bool)
            sub = net[mask]
            n = int(mask.sum())
            pf = profit_factor(sub) if n else float("nan")
        else:
            n, pf = 0, float("nan")
        out[f"Regime {name} Trades"] = n
        out[f"Regime {name} PF"] = pf
        if n >= min_n and not math.isnan(pf) and pf < 1.0:
            failing += 1
    out["Failing Regimes"] = failing
    return out


def trade_statistics(trades: pd.DataFrame, cfg: Dict) -> Dict[str, float]:
    """Full reporting statistics for one set of trades. Rates are NaN with zero trades."""
    initial = float(cfg["costs"]["initial_balance"])
    if trades.empty:
        return {
            "Total Trades": 0, "Winning Trades": 0, "Losing Trades": 0, "Zero Trades": 0,
            "Win Rate": np.nan, "Wilson 95% Lower": np.nan, "Wilson 95% Upper": np.nan,
            "Net P&L (points)": 0.0, "Gross Profit (points)": 0.0, "Gross Loss (points)": 0.0,
            "Profit Factor": np.nan, "Expectancy (points)": np.nan, "Max Drawdown (points)": 0.0,
            "Initial Balance (INR)": round(initial, 2), "Final Balance (INR)": round(initial, 2),
            "Total Return (%)": 0.0,
            **_regime_stats(trades, cfg),
        }
    net = trades["Net P&L (points)"].to_numpy(dtype=float)
    wins = int((net > 0).sum())
    losses = int((net < 0).sum())
    zeros = int((net == 0).sum())
    decided = wins + losses
    lo, hi = wilson_interval(wins, decided)
    final_balance = float(trades["Balance After (INR)"].iloc[-1])
    gp = float(net[net > 0].sum())
    gl = float(-net[net < 0].sum())
    return {
        "Total Trades": int(len(net)),
        "Winning Trades": wins,
        "Losing Trades": losses,
        "Zero Trades": zeros,
        "Win Rate": wins / decided if decided else float("nan"),
        "Wilson 95% Lower": lo,
        "Wilson 95% Upper": hi,
        "Net P&L (points)": round(float(net.sum()), 2),
        "Gross Profit (points)": round(gp, 2),
        "Gross Loss (points)": round(gl, 2),
        "Profit Factor": profit_factor(net),
        "Expectancy (points)": round(float(net.mean()), 4),
        "Max Drawdown (points)": round(max_drawdown(net), 2),
        "Initial Balance (INR)": round(initial, 2),
        "Final Balance (INR)": round(final_balance, 2),
        "Total Return (%)": round((final_balance - initial) / initial * 100.0, 2) if initial else float("nan"),
        **_regime_stats(trades, cfg),
    }


def shrunk_profit_factor(stats: Dict[str, float], obj_cfg: Dict) -> float:
    """Capped and shrunk profit factor used for fit-derived weights: 1 + (PF_capped - 1) * n / (n + k).

    Returns NaN when there are no trades or the raw PF is undefined.
    """
    n = int(stats.get("Total Trades", 0) or 0)
    raw = stats.get("Profit Factor")
    if n == 0 or raw is None or math.isnan(float(raw)):
        return float("nan")
    raw = float(raw)
    cap = float(obj_cfg["pf_cap"])
    pf_capped = cap if math.isinf(raw) else min(raw, cap)
    shrink = n / (n + float(obj_cfg["shrink_k"]))
    return 1.0 + (pf_capped - 1.0) * shrink


def _objective(stats: Dict[str, float], cfg: Dict, n_indicators: int, min_pf: float) -> Dict[str, object]:
    """Core of the Agent 2 objective with early exit. See ``objective_score``."""
    obj = cfg["objective"]
    # 1. Cheap checks first: trade-count floor and raw profit factor. Nothing below runs for a pruned candidate.
    n = int(stats["Total Trades"])
    raw_pf = stats["Profit Factor"]
    raw_pf = float("nan") if raw_pf is None else float(raw_pf)
    if n < int(obj["min_trades"]):
        return {"score": NEG_INF, "raw_pf": raw_pf, "status": "INSUFFICIENT_TRADES",
                "pf_capped": float("nan"), "shrink": 0.0}
    if math.isnan(raw_pf):
        # No profit and no loss: the factor is undefined and must not rank as an edge.
        return {"score": NEG_INF, "raw_pf": raw_pf, "status": "UNDEFINED_PF",
                "pf_capped": float("nan"), "shrink": 0.0}
    if raw_pf <= float(min_pf):
        return {"score": NEG_INF, "raw_pf": raw_pf, "status": "PRUNED_PF",
                "pf_capped": float("nan"), "shrink": 0.0}

    # 2. Statistical reliability gate: fail closed when the Wilson lower bound is missing or too low.
    wl = stats.get("Wilson 95% Lower")
    wu = stats.get("Wilson 95% Upper")
    wl = float("nan") if wl is None else float(wl)
    wu = float("nan") if wu is None else float(wu)
    if math.isnan(wl) or wl < float(obj.get("min_wilson_lower", 0.0)):
        return {"score": NEG_INF, "raw_pf": raw_pf, "status": "LOW_WILSON_LOWER",
                "pf_capped": float("nan"), "shrink": 0.0}

    # 3. Capped and shrunk profit factor.
    cap = float(obj["pf_cap"])
    pf_capped = cap if math.isinf(raw_pf) else min(raw_pf, cap)
    shrink = n / (n + float(obj["shrink_k"]))
    base = 1.0 + (pf_capped - 1.0) * shrink

    # 3. Drawdown and complexity penalties (kept unchanged).
    gross_profit = max(float(stats["Gross Profit (points)"]), 1.0)
    dd_term = float(obj["drawdown_weight"]) * float(stats["Max Drawdown (points)"]) / gross_profit
    score = base - float(obj["complexity_penalty"]) * n_indicators - dd_term

    # 4. Uncertainty penalty: a wider Wilson interval ranks lower, so tighter evidence wins ties.
    width = wu - wl if not math.isnan(wu) else 1.0
    score -= float(obj.get("wilson_width_weight", 0.0)) * width

    # 5. Regime penalty: only when more active regimes fail (PF < 1) than the allowance.
    failing = int(stats.get("Failing Regimes", 0) or 0)
    if failing > int(obj.get("max_failing_regimes", 10**9)):
        score -= float(obj.get("regime_penalty", 0.0)) * failing
    return {"score": float(score), "raw_pf": raw_pf, "status": "OK",
            "pf_capped": float(pf_capped), "shrink": float(shrink), "failing_regimes": failing,
            "wilson_width": float(width)}


def objective_score(stats: Dict[str, float], cfg: Dict, n_indicators: int,
                    min_pf: float = -np.inf) -> Tuple[float, float]:
    """Agent 2 optimisation score with early exit. Returns ``(objective_score, raw_profit_factor)``.

    Order of evaluation:
      1. trade count against ``objective.min_trades``; below the floor returns (-inf, raw_pf);
      2. raw profit factor; NaN returns -inf, and raw_pf <= min_pf returns -inf (pruned);
      3. capped and shrunk PF, then the drawdown and complexity penalties.

    score = 1 + (PF_capped - 1) * shrink  -  complexity_penalty * n_indicators
                                          -  drawdown_weight * drawdown / max(gross_profit, 1)
    where PF_capped = min(PF, pf_cap) (zero-loss PF is set to pf_cap) and
    shrink = n / (n + shrink_k) pulls thin samples toward a neutral factor of 1.
    The raw profit factor is always returned, even when the candidate is pruned, so callers can rank by it.
    """
    result = _objective(stats, cfg, n_indicators, min_pf)
    return float(result["score"]), float(result["raw_pf"])


def objective_details(stats: Dict[str, float], cfg: Dict, n_indicators: int,
                      min_pf: float = -np.inf) -> Dict[str, object]:
    """Same computation as ``objective_score``, with status and capped-PF fields for reporting."""
    return _objective(stats, cfg, n_indicators, min_pf)


def performance_status(stats: Dict[str, float], min_trades: int) -> str:
    """Agent 1 status for an individual strategy (reporting only, not used for selection)."""
    n = int(stats["Total Trades"])
    if n == 0:
        return "NO_TRADES"
    if n < min_trades:
        return "INSUFFICIENT_TRADES"
    pf = stats["Profit Factor"]
    if pf is None or (isinstance(pf, float) and math.isnan(pf)):
        return "UNDEFINED_PF"
    return "POSITIVE" if pf > 1.0 else "NEGATIVE"
