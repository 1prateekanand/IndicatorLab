"""LangGraph node functions. Each node returns a partial state update.

Errors are raised, not swallowed: LangGraph's checkpoint keeps the last successful state, so a
resumed run restarts from the failed node and reuses every completed fold stored in SQLite.
"""

from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict

from lgi.agents.agent1_individual import run_individual
from lgi.agents.agent2_optimizer import build_pool, run_group_fold, summarise_group
from lgi.graph.state import PipelineState
from lgi.reporting.report import write_data_quality, write_final_report, write_leaderboards
from lgi.runtime import Runtime, config_fingerprint
from lgi.storage.store import RunStore
from lgi.strategies.codegen import compile_report
from lgi.validation.walk_forward import assert_folds_valid, build_folds

log = logging.getLogger("lgi.graph")


class Nodes:
    def __init__(self, cfg: dict, rt: Runtime, store: RunStore, config_path: str,
                 catalogue_hash: str):
        self.cfg = cfg
        self.rt = rt
        self.store = store
        self.config_path = config_path
        self.catalogue_hash = catalogue_hash

    # 1 ---------------------------------------------------------------------
    def init_run(self, state: PipelineState) -> Dict[str, Any]:
        fp = config_fingerprint(self.cfg)
        self.store.register_run(fp, self.config_path, self.cfg["data"]["source"], self.catalogue_hash)
        log.info("run %s initialised fingerprint=%s source=%s",
                 self.store.run_id, fp, self.cfg["data"]["source"])
        return {"run_id": self.store.run_id, "stage": "init", "fingerprint": fp,
                "data_source": self.cfg["data"]["source"], "errors": [],
                "group_index": 0, "fold_index": 0, "group_summaries": [], "groups": [],
                "folds": [], "individual_done": False}

    # 2 ---------------------------------------------------------------------
    def load_data(self, state: PipelineState) -> Dict[str, Any]:
        self.rt.ensure_frame()
        report = self.rt.data_report.to_dict()
        n_bars = len(self.rt.bars)
        write_data_quality(self.store.run_dir, report, {
            "bars after resampling": n_bars,
            "timeframe": self.cfg["data"]["timeframe"],
            "session start": self.cfg["data"]["session_start"],
            "square-off": self.cfg["data"]["square_off_time"],
        })
        return {"stage": "data_loaded", "n_bars": n_bars}

    # 3 ---------------------------------------------------------------------
    def compile_catalogue(self, state: PipelineState) -> Dict[str, Any]:
        self.rt.ensure_catalogue()
        rep = compile_report(self.rt.specs)
        if rep["strategies_invalid"]:
            raise RuntimeError(f"{rep['strategies_invalid']} strategies failed validation: "
                               f"{list(rep['invalid_details'])[:5]}")
        groups = [g for g in self.cfg["groups"]
                  if build_pool(self.rt, g)]
        with open(os.path.join(self.store.run_dir, "catalogue_report.json"), "w", encoding="utf-8") as fh:
            json.dump(rep, fh, indent=2, default=str)
        return {"stage": "catalogue_compiled", "n_strategies": rep["strategies_total"],
                "n_eligible": rep["strategies_eligible"], "groups": groups}

    # 4 ---------------------------------------------------------------------
    def plan_folds(self, state: PipelineState) -> Dict[str, Any]:
        self.rt.ensure_data()
        folds = build_folds(self.rt.bars["timestamp"], self.cfg["walk_forward"])
        if not folds:
            raise RuntimeError("walk-forward produced no folds: check data span and walk_forward settings")
        assert_folds_valid(folds)
        fold_dicts = [f.to_dict() for f in folds]
        log.info("planned %d folds", len(fold_dicts))
        return {"stage": "folds_planned", "folds": fold_dicts}

    # 5 Agent 1 -------------------------------------------------------------
    def individual_run(self, state: PipelineState) -> Dict[str, Any]:
        rows = run_individual(self.rt, self.store.trades_dir)
        self.store.save_individual(rows)
        return {"stage": "individual_done", "individual_done": True}

    # 6 ---------------------------------------------------------------------
    def select_group(self, state: PipelineState) -> Dict[str, Any]:
        idx = state.get("group_index", 0)
        group = state["groups"][idx]
        log.info("group %s started", group)
        return {"stage": f"group:{group}", "fold_index": 0}

    # 7 Agent 2 fold loop ---------------------------------------------------
    def fold_step(self, state: PipelineState) -> Dict[str, Any]:
        group = state["groups"][state["group_index"]]
        fold = state["folds"][state["fold_index"]]
        if not self.store.has_fold(group, fold["fold"]):
            record = run_group_fold(self.rt, group, fold, self.store.trades_dir)
            self.store.save_fold(record)
            log.info("group %s fold %d status=%s", group, fold["fold"], record["status"])
        else:
            log.info("group %s fold %d already stored, skipping", group, fold["fold"])
        return {"fold_index": state["fold_index"] + 1}

    def folds_remaining(self, state: PipelineState) -> str:
        return "fold_step" if state["fold_index"] < len(state["folds"]) else "group_finish"

    # 8 ---------------------------------------------------------------------
    def group_finish(self, state: PipelineState) -> Dict[str, Any]:
        group = state["groups"][state["group_index"]]
        records = self.store.load_folds(group)
        summary = summarise_group(self.rt, group, records)
        summaries = list(state.get("group_summaries", [])) + [summary]
        log.info("group %s finished oos_trades=%d", group, summary["oos_stats"]["Total Trades"])
        return {"group_summaries": summaries, "group_index": state["group_index"] + 1}

    def groups_remaining(self, state: PipelineState) -> str:
        return "select_group" if state["group_index"] < len(state["groups"]) else "persist"

    # 9 ---------------------------------------------------------------------
    def persist(self, state: PipelineState) -> Dict[str, Any]:
        individual = self.store.load_individual()
        summaries = state.get("group_summaries", [])
        fold_records = []
        for group in state.get("groups", []):
            fold_records.extend(self.store.load_folds(group))
        write_leaderboards(self.store.run_dir, individual, summaries, fold_records)
        meta = {"run_id": self.store.run_id, "data_source": state["data_source"],
                "fingerprint": state["fingerprint"]}
        path = write_final_report(self.store.run_dir, meta, individual, summaries,
                                  len(state.get("folds", [])))
        self.store.set_status("COMPLETE")
        return {"stage": "complete", "final_report": path}
