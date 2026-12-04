"""Safe rule language for strategy catalogue entries.

Rules are parsed into a small AST and evaluated with pandas/numpy. Nothing is passed to
``eval`` or ``exec``. Every bar's result depends only on the current and earlier bars
(look-ahead safe): all shifts and rolling windows look backwards.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple, Union

import numpy as np
import pandas as pd


class RuleError(ValueError):
    """Raised for malformed or unsupported rule text."""


# ---------------------------------------------------------------------------
# Function signatures: name -> (min_args, max_args). Argument kinds are checked in _check.
# ---------------------------------------------------------------------------
FUNCTIONS: Dict[str, Tuple[int, int]] = {
    "cross_above": (2, 2), "cross_below": (2, 2),
    "above": (2, 2), "below": (2, 2),
    "rising": (2, 2), "falling": (2, 2),
    "flip_to": (2, 2), "is": (2, 2), "consec": (3, 3),
    "after_below": (3, 3), "after_above": (3, 3),
    "breaks_high": (2, 2), "breaks_low": (2, 2),
    "rise_by": (3, 3), "drop_from_peak": (3, 3),
    "touch": (1, 1), "zero": (1, 1),
    "bull_candle": (0, 0), "bear_candle": (0, 0),
    "lag1": (1, 1), "recent": (2, 2),
}
# Functions whose first argument is a boolean sub-expression.
EXPR_FUNCTIONS = {"lag1", "recent"}
# Functions that may appear without parentheses.
BARE_FUNCTIONS = {"bull_candle", "bear_candle"}
# Functions whose argument at the position listed is a window length (integer).
WINDOW_ARG = {"rising": 1, "falling": 1, "consec": 2, "after_below": 2, "after_above": 2,
              "breaks_high": 1, "breaks_low": 1, "rise_by": 2, "drop_from_peak": 2, "recent": 1}


_TOKEN_RE = re.compile(
    r"\s*(?:(?P<NUM>-?\d+(?:\.\d+)?)|(?P<NAME>[A-Za-z_][A-Za-z0-9_]*)|(?P<STR>'[^']*')"
    r"|(?P<LP>\()|(?P<RP>\))|(?P<COMMA>,))"
)


@dataclass(frozen=True)
class Token:
    kind: str
    text: str


def tokenize(text: str) -> List[Token]:
    """Split rule text into tokens. Unknown characters raise RuleError."""
    tokens: List[Token] = []
    pos = 0
    text = text.rstrip()
    while pos < len(text):
        m = _TOKEN_RE.match(text, pos)
        if not m or m.end() == pos:
            raise RuleError(f"Unexpected character at position {pos} in rule: {text!r}")
        kind = m.lastgroup
        tokens.append(Token(kind, m.group(kind)))
        pos = m.end()
    return tokens


class _Parser:
    def __init__(self, tokens: Sequence[Token], source: str):
        self.tokens = list(tokens)
        self.i = 0
        self.source = source

    def peek(self, offset: int = 0):
        j = self.i + offset
        return self.tokens[j] if j < len(self.tokens) else None

    def take(self, kind: str = None, text: str = None) -> Token:
        tok = self.peek()
        if tok is None or (kind and tok.kind != kind) or (text and tok.text != text):
            raise RuleError(f"Expected {kind or text} at token {self.i} in rule: {self.source!r}")
        self.i += 1
        return tok

    def parse(self):
        node = self.expr()
        if self.peek() is not None:
            raise RuleError(f"Unexpected trailing token {self.peek().text!r} in rule: {self.source!r}")
        return node

    def expr(self):
        items = [self.and_expr()]
        while self.peek() and self.peek().kind == "NAME" and self.peek().text == "OR":
            self.take()
            items.append(self.and_expr())
        return items[0] if len(items) == 1 else ("or", items)

    def and_expr(self):
        items = [self.unary()]
        while self.peek() and self.peek().kind == "NAME" and self.peek().text == "AND":
            self.take()
            items.append(self.unary())
        return items[0] if len(items) == 1 else ("and", items)

    def unary(self):
        tok = self.peek()
        if tok is None:
            raise RuleError(f"Unexpected end of rule: {self.source!r}")
        if tok.kind == "LP":
            self.take()
            node = self.expr()
            self.take("RP")
            return node
        if tok.kind != "NAME":
            raise RuleError(f"Expected a condition, found {tok.text!r} in rule: {self.source!r}")
        name = self.take().text
        if self.peek() and self.peek().kind == "LP":
            self.take("LP")
            args = []
            if self.peek() and self.peek().kind != "RP":
                args.append(self.arg())
                while self.peek() and self.peek().kind == "COMMA":
                    self.take("COMMA")
                    args.append(self.arg())
            self.take("RP")
            return ("call", name, tuple(args))
        if name in BARE_FUNCTIONS:
            return ("call", name, ())
        raise RuleError(f"'{name}' must be followed by '(' in rule: {self.source!r}")

    def arg(self):
        tok = self.peek()
        if tok is None:
            raise RuleError(f"Missing argument in rule: {self.source!r}")
        if tok.kind == "NUM":
            self.take()
            return ("num", float(tok.text))
        if tok.kind == "STR":
            self.take()
            return ("str", tok.text[1:-1])
        if tok.kind == "NAME":
            nxt = self.peek(1)
            if nxt and nxt.kind == "LP":
                return self.unary()
            self.take()
            return ("id", tok.text)
        if tok.kind == "LP":
            self.take()
            node = self.expr()
            self.take("RP")
            return node
        raise RuleError(f"Bad argument {tok.text!r} in rule: {self.source!r}")


def parse_rule(text: str):
    """Parse rule text into an AST. Raises RuleError on malformed input."""
    if not isinstance(text, str) or not text.strip():
        raise RuleError("Empty rule")
    return _Parser(tokenize(text), text).parse()


def validate_ast(node, known_series: Iterable[str]) -> List[str]:
    """Static checks: function names, arity, argument kinds, known series names.

    Returns a list of error strings (empty when valid).
    """
    known = set(known_series)
    errors: List[str] = []

    def walk(n):
        kind = n[0]
        if kind in ("and", "or"):
            for child in n[1]:
                walk(child)
            return
        if kind in ("num", "str", "id"):
            if kind == "id" and n[1] not in known:
                errors.append(f"unknown series '{n[1]}'")
            return
        if kind != "call":
            errors.append(f"internal: unexpected node {kind}")
            return
        name, args = n[1], n[2]
        if name not in FUNCTIONS:
            errors.append(f"unknown function '{name}'")
            return
        lo, hi = FUNCTIONS[name]
        if not lo <= len(args) <= hi:
            errors.append(f"'{name}' takes {lo}-{hi} arguments, got {len(args)}")
            return
        for idx, arg in enumerate(args):
            if name in EXPR_FUNCTIONS and idx == 0:
                if arg[0] == "call" or arg[0] in ("and", "or"):
                    walk(arg)
                else:
                    errors.append(f"'{name}' first argument must be a condition")
                continue
            if arg[0] == "call":
                walk(arg)
                continue
            if arg[0] in ("and", "or"):
                walk(arg)
                continue
            if name in WINDOW_ARG and idx == WINDOW_ARG[name]:
                if arg[0] != "num" or arg[1] != int(arg[1]) or arg[1] < 1:
                    errors.append(f"'{name}' window argument must be a positive integer")
                continue
            if name == "is" and idx == 1 or name == "flip_to" and idx == 1:
                if arg[0] != "num":
                    errors.append(f"'{name}' value must be a number")
                continue
            if name == "consec" and idx == 1:
                if arg[0] != "num":
                    errors.append("'consec' value must be a number")
                continue
            walk(arg)

    walk(node)
    return errors


def lookback(node) -> int:
    """Largest number of earlier bars any part of the rule may look at (warm-up hint)."""
    if node[0] in ("and", "or"):
        return max((lookback(c) for c in node[1]), default=0)
    if node[0] != "call":
        return 0
    name, args = node[1], node[2]
    own = 0
    for idx, arg in enumerate(args):
        if idx in (1, 2) and arg[0] == "num" and name in WINDOW_ARG and WINDOW_ARG[name] == idx:
            own = max(own, int(arg[1]) + 1)
    return max([own, 1] + [lookback(a) + 1 for a in args if a[0] in ("call", "and", "or")])


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
Series = pd.Series
Operand = Union[Series, float]


def _shift(s: Series, k: int = 1) -> Series:
    return s.shift(k)


def _as_bool(s: Series) -> Series:
    return s.fillna(False).astype(bool)


class Evaluator:
    """Evaluates parsed rules against a DataFrame of named series (index = bar position)."""

    def __init__(self, frame: pd.DataFrame):
        self.frame = frame
        self.index = frame.index

    def _operand(self, node) -> Operand:
        kind = node[0]
        if kind == "num":
            return float(node[1])
        if kind == "id":
            return self.frame[node[1]].astype(float)
        if kind == "str":
            return node[1]
        return self.bool(node)

    def bool(self, node) -> Series:
        """Evaluate a node to a boolean Series aligned to the frame index."""
        kind = node[0]
        if kind == "and":
            out = self.bool(node[1][0])
            for child in node[1][1:]:
                out = out & self.bool(child)
            return _as_bool(out)
        if kind == "or":
            out = self.bool(node[1][0])
            for child in node[1][1:]:
                out = out | self.bool(child)
            return _as_bool(out)
        if kind != "call":
            raise RuleError(f"Cannot evaluate node {kind} as a condition")
        return _as_bool(self._call(node[1], node[2]))

    def _series(self, op: Operand) -> Series:
        if isinstance(op, Series):
            return op
        return pd.Series(float(op), index=self.index)

    def _call(self, name: str, args) -> Series:
        if name in ("cross_above", "cross_below"):
            a = self._series(self._operand(args[0]))
            b = self._series(self._operand(args[1]))
            if name == "cross_above":
                return (a > b) & (_shift(a) <= _shift(b))
            return (a < b) & (_shift(a) >= _shift(b))
        if name in ("above", "below"):
            a = self._series(self._operand(args[0]))
            b = self._series(self._operand(args[1]))
            return (a > b) if name == "above" else (a < b)
        if name in ("rising", "falling"):
            a = self._series(self._operand(args[0]))
            n = int(args[1][1])
            step = a.diff()
            cond = (step > 0) if name == "rising" else (step < 0)
            return self._window_count(cond, n) == n
        if name == "flip_to":
            a = self._series(self._operand(args[0]))
            v = float(args[1][1])
            return (a == v) & (_shift(a) != v)
        if name == "is":
            a = self._series(self._operand(args[0]))
            return a == float(args[1][1])
        if name == "consec":
            a = self._series(self._operand(args[0]))
            v, n = float(args[1][1]), int(args[2][1])
            return self._window_count(a == v, n) == n
        if name in ("after_below", "after_above"):
            a = self._series(self._operand(args[0]))
            b = self._series(self._operand(args[1]))
            n = int(args[2][1])
            cond = (a < b) if name == "after_below" else (a > b)
            prior = _shift(self._window_count(cond, n))
            return prior == n
        if name in ("breaks_high", "breaks_low"):
            a = self._series(self._operand(args[0]))
            n = int(args[1][1])
            if name == "breaks_high":
                return a > a.rolling(n, min_periods=n).max().shift(1)
            return a < a.rolling(n, min_periods=n).min().shift(1)
        if name == "rise_by":
            a = self._series(self._operand(args[0]))
            d, n = float(args[1][1]), int(args[2][1])
            return (a - a.rolling(n + 1, min_periods=n + 1).min()) >= d
        if name == "drop_from_peak":
            a = self._series(self._operand(args[0]))
            d, n = float(args[1][1]), int(args[2][1])
            return (a.rolling(n + 1, min_periods=n + 1).max() - a) >= d
        if name == "touch":
            a = self._series(self._operand(args[0]))
            return (self.frame["low"] <= a) & (a <= self.frame["high"])
        if name == "zero":
            a = self._series(self._operand(args[0]))
            return a.abs() <= 1e-9
        if name == "bull_candle":
            return self.frame["close"] > self.frame["open"]
        if name == "bear_candle":
            return self.frame["close"] < self.frame["open"]
        if name == "lag1":
            return _shift(self.bool(args[0]).astype(float)).fillna(0).astype(bool)
        if name == "recent":
            n = int(args[1][1])
            return self._window_count(self.bool(args[0]), n) > 0
        raise RuleError(f"Unsupported function {name}")

    @staticmethod
    def _window_count(cond: Series, n: int) -> Series:
        """Number of True values in the last n bars including the current bar."""
        return cond.astype(float).rolling(n, min_periods=n).sum()

    def evaluate(self, node) -> np.ndarray:
        return self.bool(node).to_numpy(dtype=bool)


def evaluate_rule(text: str, frame: pd.DataFrame) -> np.ndarray:
    """Convenience: parse and evaluate one rule string against a frame."""
    return Evaluator(frame).evaluate(parse_rule(text))


def side_direction(side: str, frame: pd.DataFrame) -> np.ndarray:
    """Return +1 / -1 / 0 per bar for a side keyword.

    long / short are fixed. follow = sign of close change, follow_candle = sign of
    close-open, slope = sign of LRS_20, momentum = sign of TTM_MOM. NaN gives 0.
    """
    n = len(frame)
    if side == "long":
        return np.ones(n, dtype=np.int8)
    if side == "short":
        return -np.ones(n, dtype=np.int8)
    if side == "follow":
        raw = frame["close"].diff()
    elif side == "follow_candle":
        raw = frame["close"] - frame["open"]
    elif side == "slope":
        raw = frame["LRS_20"]
    elif side == "momentum":
        raw = frame["TTM_MOM"]
    else:
        raise RuleError(f"Unknown side '{side}'")
    return np.sign(raw.fillna(0.0).to_numpy()).astype(np.int8)


SIDE_KEYWORDS = {"long", "short", "follow", "follow_candle", "slope", "momentum"}
EXIT_SIDES = {"any", "long", "short"}
