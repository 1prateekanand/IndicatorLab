"""Agent 1: strategy code generation (compile and validate) and individual backtests.

Each eligible catalogue strategy is compiled by the safe DSL, turned into signal arrays and run
through the shared engine on the full bar history. Results are REPORTING ONLY. Agent 2 never reads
these full-period numbers for selection, because doing so would leak future information into the
optimisation.
"""

from __future__ import annotations

import logging
import os
from typing import Dict, List

from lgi.backtest.engine import assert_no_overnight, run_backtest
from lgi.backtest.metrics import performance_status, trade_statistics
from lgi.runtime import Runtime

log = logging.getLogger("lgi.agent1")


def run_individual(rt: Runtime, trades_dir: str) -> List[Dict]:
    """Run every strategy on the full history. Returns one summary row per catalogue strategy."""
    rt.ensure_catalogue()
    os.makedirs(trades_dir, exist_ok=True)
    min_trades = int(rt.cfg["individual"]["min_trades"])
    limit = rt.cfg["individual"].get("max_strategies")
    specs = rt.specs if limit is None else rt.specs[: int(limit)]
    rows: List[Dict] = []
    for spec in specs:
        if not spec.eligible:
            rows.append({
                "Strategy": spec.id, "Indicator": spec.indicator, "Group": spec.group,
                "Status": "INELIGIBLE", "Reason": spec.reason or "; ".join(spec.errors),
                "Version": spec.version,
            })
            continue
        entry, exit_l, exit_s, contradictory = rt.signals(spec.id)
        trades = run_backtest(rt.bars, entry, exit_l, exit_s, rt.cfg, spec.id)
        assert_no_overnight(trades)
        stats = trade_statistics(trades, rt.cfg)
        status = performance_status(stats, min_trades)
        trades.to_csv(os.path.join(trades_dir, f"{spec.id}.csv"), index=False)
        rows.append({
            "Strategy": spec.id, "Indicator": spec.indicator, "Group": spec.group,
            "Status": status, "Contradictory bars": contradictory, "Version": spec.version,
            **stats,
        })
    log.info("agent1 completed rows=%d", len(rows))
    return rows
