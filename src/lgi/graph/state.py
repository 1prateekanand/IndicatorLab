"""LangGraph state. Holds only small JSON-serialisable values; bars, frames and signals live in Runtime."""

from __future__ import annotations

from typing import Any, Dict, List, TypedDict


class PipelineState(TypedDict, total=False):
    run_id: str
    stage: str
    fingerprint: str
    data_source: str
    n_bars: int
    n_strategies: int
    n_eligible: int
    folds: List[Dict[str, Any]]
    groups: List[str]
    group_index: int
    fold_index: int
    individual_done: bool
    group_summaries: List[Dict[str, Any]]
    errors: List[str]
    final_report: str
