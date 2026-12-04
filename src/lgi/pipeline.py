"""High-level driver: load config, apply overrides, run or resume the LangGraph pipeline."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import logging
import os
import sqlite3
from typing import Any, Dict, Optional

import yaml

from lgi.graph.nodes import Nodes
from lgi.graph.workflow import build_graph, open_checkpointer, thread_config
from lgi.runtime import Runtime
from lgi.storage.store import RunStore

log = logging.getLogger("lgi")

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
DEFAULT_CONFIG = os.path.join(PROJECT_ROOT, "config", "config.yaml")
CATALOGUE = os.path.join(PROJECT_ROOT, "config", "strategy_catalogue.yaml")

# Smoke overrides: a short, fast, clearly labelled synthetic run that exercises every node.
SMOKE_OVERRIDES: Dict[str, Any] = {
    "data": {"source": "synthetic", "synthetic_days": 540},
    "walk_forward": {"train_months": 4, "test_months": 2, "step_months": 2, "min_train_bars": 200},
    "search": {"max_iters": 4, "max_evals": 400, "patience": 3},
    "individual": {"max_strategies": 20},
    "groups": ["A"],
}


def load_config(path: str = DEFAULT_CONFIG, overrides: Optional[Dict[str, Any]] = None) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if overrides:
        for section, values in overrides.items():
            if isinstance(values, dict) and isinstance(cfg.get(section), dict):
                cfg[section].update(values)
            else:
                cfg[section] = values
    return cfg


def _resolve(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(PROJECT_ROOT, path)


def _catalogue_hash(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def _has_checkpoint(path: str, run_id: str) -> bool:
    if not os.path.exists(path):
        return False
    conn = sqlite3.connect(path)
    try:
        tables = {row[0] for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'")}
        for table in ("checkpoints", "checkpoint_writes"):
            if table not in tables:
                continue
            columns = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
            if "thread_id" not in columns:
                raise RuntimeError(f"checkpoint database has an unexpected {table} schema: {path}")
            if conn.execute(
                f"SELECT 1 FROM {table} WHERE thread_id=? LIMIT 1", (run_id,)
            ).fetchone():
                return True
        return False
    finally:
        conn.close()


def run_pipeline(config_path: str = DEFAULT_CONFIG, run_id: Optional[str] = None,
                 resume: bool = False, overrides: Optional[Dict[str, Any]] = None,
                 catalogue_path: str = CATALOGUE) -> Dict[str, Any]:
    base_cfg = load_config(config_path, copy.deepcopy(overrides) if overrides else None)
    run_root = _resolve(base_cfg["project"]["run_root"])
    if resume:
        if not run_id:
            raise ValueError("resume requires the run id")
    current_catalogue_hash = _catalogue_hash(catalogue_path)
    if resume:
        run_dir = os.path.join(run_root, run_id)
        saved = os.path.join(run_dir, "config_used.yaml")
        if not os.path.exists(saved):
            raise FileNotFoundError(f"no saved config for run {run_id}: {saved}")
        # Resume always uses the configuration the run started with, never the current defaults.
        cfg = load_config(saved)
    else:
        cfg = load_config(config_path, copy.deepcopy(overrides) if overrides else None)
        source = cfg["data"]["source"]
        if run_id is None:
            stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
            run_id = f"{'synthetic' if source == 'synthetic' else 'run'}_{stamp}"
        run_dir = os.path.join(run_root, run_id)
        if os.path.exists(os.path.join(run_dir, "config_used.yaml")):
            raise FileExistsError(f"run {run_id} already exists; use resume or a new run id")
        checkpoint_db = _resolve(cfg["project"]["checkpoint_db"])
        if _has_checkpoint(checkpoint_db, run_id):
            raise FileExistsError(
                f"run {run_id} already has stale checkpoint state in {checkpoint_db}; "
                "use resume or a new run id"
            )
        os.makedirs(run_dir, exist_ok=True)
        with open(os.path.join(run_dir, "config_used.yaml"), "w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False)

    store = RunStore(_resolve(cfg["project"]["experiment_db"]), run_dir, run_id)
    if resume:
        metadata = store.run_metadata()
        stored_hash = metadata.get("catalogue_hash") if metadata else None
        if stored_hash != current_catalogue_hash:
            store.close()
            raise ValueError(
                f"cannot resume run {run_id}: strategy catalogue hash differs "
                f"(stored={stored_hash!r}, current={current_catalogue_hash!r})"
            )
    rt = Runtime(cfg=cfg, catalogue_path=catalogue_path)
    nodes = Nodes(cfg, rt, store, config_path, current_catalogue_hash)
    checkpointer = open_checkpointer(_resolve(cfg["project"]["checkpoint_db"]))
    graph = build_graph(nodes, checkpointer)
    tcfg = thread_config(run_id)
    log.info("pipeline %s run_id=%s resume=%s", "resume" if resume else "start", run_id, resume)
    try:
        if resume:
            state = graph.invoke(None, tcfg)
        else:
            state = graph.invoke({}, tcfg)
    finally:
        store.close()
    return {"run_id": run_id, "run_dir": run_dir, "state": state}
