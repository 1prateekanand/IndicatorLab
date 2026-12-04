"""Catalogue loading, rule compilation and signal generation (Agent 1 core).

Agent 1 reads the catalogue, parses every rule with the safe DSL, validates it against the
computed indicator columns and side keywords, records a versioned hash of the compiled form,
and produces signal arrays for the shared backtest engine. Nothing here executes text as code.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml

from lgi.strategies.dsl import (
    EXIT_SIDES, SIDE_KEYWORDS, Evaluator, RuleError, lookback, parse_rule, side_direction, validate_ast,
)

log = logging.getLogger(__name__)


@dataclass
class EntryRule:
    text: str
    side: str
    ast: tuple


@dataclass
class ExitRule:
    text: str
    applies_to: str  # any | long | short
    ast: tuple


@dataclass
class StrategySpec:
    id: str
    indicator: str
    group: str
    variant: int
    status: str                 # eligible | ineligible
    reason: str = ""
    entries: List[EntryRule] = field(default_factory=list)
    exits: List[ExitRule] = field(default_factory=list)
    note: str = ""
    errors: List[str] = field(default_factory=list)
    lookback_bars: int = 0
    version: str = ""           # sha256 of the canonical compiled form

    @property
    def eligible(self) -> bool:
        return self.status == "eligible" and not self.errors


@dataclass
class IndicatorSpec:
    id: str
    group: str
    name: str
    status: str
    reason: str = ""


def _render(node) -> str:
    kind = node[0]
    if kind == "and":
        return "(" + " AND ".join(_render(c) for c in node[1]) + ")"
    if kind == "or":
        return "(" + " OR ".join(_render(c) for c in node[1]) + ")"
    if kind == "num":
        return repr(float(node[1]))
    if kind == "id":
        return node[1]
    if kind == "str":
        return repr(node[1])
    if kind == "call":
        inner = ",".join(_render(a) for a in node[2])
        return f"{node[1]}({inner})"
    raise RuleError(f"cannot render node {kind}")


def load_catalogue(path: str) -> Tuple[List[IndicatorSpec], List[StrategySpec], List[str]]:
    """Read the YAML catalogue. Structural problems are returned as strings, not raised."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    problems: List[str] = []
    indicators: List[IndicatorSpec] = []
    for item in raw.get("indicators", []):
        for key in ("id", "group", "name", "status"):
            if key not in item:
                problems.append(f"indicator {item.get('id', '?')} missing '{key}'")
        indicators.append(IndicatorSpec(
            id=item.get("id", "?"), group=item.get("group", "?"), name=item.get("name", ""),
            status=item.get("status", "ineligible"), reason=item.get("reason", ""),
        ))
    strategies: List[StrategySpec] = []
    for item in raw.get("strategies", []):
        sid = item.get("id", "?")
        spec = StrategySpec(
            id=sid, indicator=item.get("ind", "?"),
            group=next((i.group for i in indicators if i.id == item.get("ind")), "?"),
            variant=int(item.get("v", 0)), status=item.get("status", "eligible"),
            reason=item.get("reason", ""), note=item.get("n", ""),
        )
        for pair in item.get("e", []) or []:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                spec.errors.append(f"{sid}: entry must be [rule, side]")
                continue
            spec.entries.append(EntryRule(text=str(pair[0]), side=str(pair[1]), ast=None))
        for pair in item.get("x", []) or []:
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                spec.errors.append(f"{sid}: exit must be [rule, applies_to]")
                continue
            spec.exits.append(ExitRule(text=str(pair[0]), applies_to=str(pair[1]), ast=None))
        strategies.append(spec)
    return indicators, strategies, problems


def compile_strategies(
    strategies: Sequence[StrategySpec],
    indicators: Sequence[IndicatorSpec],
    known_series: Sequence[str],
) -> List[StrategySpec]:
    """Parse, validate and version every strategy. Errors are recorded on each spec."""
    indicator_status = {i.id: i for i in indicators}
    for spec in strategies:
        ind = indicator_status.get(spec.indicator)
        if ind is None:
            spec.errors.append(f"unknown indicator '{spec.indicator}'")
            continue
        if spec.status != "eligible":
            continue
        if ind.status != "eligible":
            spec.status = "ineligible"
            spec.reason = spec.reason or ind.reason
            continue
        if not spec.entries:
            spec.errors.append("no entry rule")
        if not spec.exits:
            spec.errors.append("no exit rule")
        seen_entry_text = set()
        for entry in spec.entries:
            if entry.side not in SIDE_KEYWORDS:
                spec.errors.append(f"unknown entry side '{entry.side}'")
            try:
                entry.ast = parse_rule(entry.text)
            except RuleError as exc:
                spec.errors.append(f"entry parse error: {exc}")
                continue
            spec.errors.extend(f"entry: {e}" for e in validate_ast(entry.ast, known_series))
            seen_entry_text.add(entry.text)
        for ex in spec.exits:
            if ex.applies_to not in EXIT_SIDES:
                spec.errors.append(f"unknown exit scope '{ex.applies_to}'")
            try:
                ex.ast = parse_rule(ex.text)
            except RuleError as exc:
                spec.errors.append(f"exit parse error: {exc}")
                continue
            spec.errors.extend(f"exit: {e}" for e in validate_ast(ex.ast, known_series))
        # Contradiction check: an identical rule used both as an entry and as an exit on
        # the same side makes the strategy fire and close on the same bar.
        for ex in spec.exits:
            if ex.text in seen_entry_text and ex.applies_to == "any":
                spec.errors.append(f"contradictory: '{ex.text}' is both entry and exit")
        if spec.entries and all(e.ast is not None for e in spec.entries):
            spec.lookback_bars = max(lookback(e.ast) for e in spec.entries)
        if spec.exits and all(x.ast is not None for x in spec.exits):
            spec.lookback_bars = max([spec.lookback_bars] + [lookback(x.ast) for x in spec.exits])
        canonical = "|".join(
            [f"E:{e.side}:{_render(e.ast)}" for e in spec.entries if e.ast is not None]
            + [f"X:{x.applies_to}:{_render(x.ast)}" for x in spec.exits if x.ast is not None]
        )
        spec.version = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return list(strategies)


def compile_report(specs: Sequence[StrategySpec]) -> Dict[str, object]:
    """Summary counts used by the pipeline report and the tests."""
    eligible = [s for s in specs if s.eligible]
    invalid = [s for s in specs if s.status == "eligible" and s.errors]
    ineligible = [s for s in specs if s.status != "eligible"]
    return {
        "strategies_total": len(specs),
        "strategies_eligible": len(eligible),
        "strategies_ineligible": len(ineligible),
        "strategies_invalid": len(invalid),
        "invalid_details": {s.id: s.errors for s in invalid},
        "ineligible_details": {s.id: s.reason for s in ineligible},
    }


def build_signals(spec: StrategySpec, frame: pd.DataFrame, evaluator: Optional[Evaluator] = None):
    """Compute entry direction and exit arrays for one compiled strategy on a full frame.

    Returns (entry_dir int8, exit_long bool, exit_short bool, contradictory_bars int).
    Multiple entry rules that fire on the same bar with opposite directions cancel out and
    are counted as contradictions.
    """
    if not spec.eligible:
        raise ValueError(f"strategy {spec.id} is not eligible: {spec.errors or spec.reason}")
    ev = evaluator or Evaluator(frame)
    n = len(frame)
    votes_long = np.zeros(n, dtype=bool)
    votes_short = np.zeros(n, dtype=bool)
    for entry in spec.entries:
        fire = ev.evaluate(entry.ast)
        direction = side_direction(entry.side, frame)
        valid = fire & (direction != 0)
        votes_long |= valid & (direction > 0)
        votes_short |= valid & (direction < 0)
    contradictory = votes_long & votes_short
    entry_dir = np.zeros(n, dtype=np.int8)
    entry_dir[votes_long & ~contradictory] = 1
    entry_dir[votes_short & ~contradictory] = -1

    exit_long = np.zeros(n, dtype=bool)
    exit_short = np.zeros(n, dtype=bool)
    for ex in spec.exits:
        fire = ev.evaluate(ex.ast)
        if ex.applies_to in ("any", "long"):
            exit_long |= fire
        if ex.applies_to in ("any", "short"):
            exit_short |= fire
    return entry_dir, exit_long, exit_short, int(contradictory.sum())
