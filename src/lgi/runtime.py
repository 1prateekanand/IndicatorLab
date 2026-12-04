"""Shared runtime context used by both agents and by the LangGraph nodes.

Holds the cleaned bars, the indicator frame, the compiled catalogue and a cache of per-strategy
signal arrays, so each expensive step runs once per process. Graph state never carries these
large objects; it only carries small JSON-serialisable summaries and file paths.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from lgi.data.loader import DataReport, load_bars
from lgi.indicators.library import compute_indicators, indicator_columns
from lgi.strategies.codegen import (
    IndicatorSpec, StrategySpec, build_signals, compile_strategies, load_catalogue,
)
from lgi.backtest.regimes import compute_regime_flags
from lgi.strategies.dsl import Evaluator

log = logging.getLogger("lgi")

CATALOGUE_PATH_DEFAULT = os.path.join("config", "strategy_catalogue.yaml")


def config_fingerprint(cfg: dict) -> str:
    """Stable hash of the parts of the config that change results (used for reproducibility)."""
    relevant = {k: cfg[k] for k in ("data", "costs", "backtest", "walk_forward", "combination",
                                    "objective", "search", "individual", "groups")}
    return hashlib.sha256(json.dumps(relevant, sort_keys=True, default=str).encode()).hexdigest()[:16]


@dataclass
class Runtime:
    cfg: dict
    catalogue_path: str = CATALOGUE_PATH_DEFAULT
    bars: Optional[pd.DataFrame] = None
    data_report: Optional[DataReport] = None
    frame: Optional[pd.DataFrame] = None
    indicators: List[IndicatorSpec] = field(default_factory=list)
    specs: List[StrategySpec] = field(default_factory=list)
    catalogue_problems: List[str] = field(default_factory=list)
    _signals: Dict[str, Tuple[np.ndarray, np.ndarray, np.ndarray, int]] = field(default_factory=dict)
    _regimes: Optional[pd.DataFrame] = None

    # ---- data -----------------------------------------------------------
    def ensure_data(self) -> None:
        if self.bars is None:
            self.bars, self.data_report = load_bars(self.cfg["data"])
            log.info("data loaded bars=%d sessions=%d source=%s",
                     len(self.bars), self.data_report.sessions, self.data_report.source)

    def ensure_frame(self) -> None:
        self.ensure_data()
        if self.frame is None:
            self.frame = compute_indicators(self.bars)
            log.info("indicators computed columns=%d", self.frame.shape[1])

    # ---- catalogue ------------------------------------------------------
    def ensure_catalogue(self) -> None:
        if self.specs:
            return
        self.ensure_frame()
        inds, specs, problems = load_catalogue(self.catalogue_path)
        known = list(indicator_columns()) + ["open", "high", "low", "close", "volume"]
        self.indicators = inds
        self.catalogue_problems = problems
        self.specs = compile_strategies(specs, inds, known)
        log.info("catalogue compiled strategies=%d eligible=%d",
                 len(self.specs), sum(1 for s in self.specs if s.eligible))

    def spec(self, strategy_id: str) -> StrategySpec:
        for s in self.specs:
            if s.id == strategy_id:
                return s
        raise KeyError(strategy_id)

    def regime_flags(self) -> pd.DataFrame:
        """Causal regime flags for every bar of the full history (computed once, then sliced by window)."""
        self.ensure_frame()
        if self._regimes is None:
            self._regimes = compute_regime_flags(self.frame, self.cfg["objective"])
        return self._regimes

    def group_of_indicator(self) -> Dict[str, str]:
        return {i.id: i.group for i in self.indicators}

    # ---- signals --------------------------------------------------------
    def signals(self, strategy_id: str):
        """Full-history signal arrays for one strategy (computed once, causal by construction)."""
        if strategy_id not in self._signals:
            self.ensure_frame()
            spec = self.spec(strategy_id)
            evaluator = Evaluator(self.frame)
            self._signals[strategy_id] = build_signals(spec, self.frame, evaluator)
        return self._signals[strategy_id]

    def slice_bars(self, start: int, end: int) -> pd.DataFrame:
        self.ensure_data()
        return self.bars.iloc[start:end].reset_index(drop=True)

    def bar_count(self) -> int:
        self.ensure_data()
        return len(self.bars)
