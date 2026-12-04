"""StateGraph wiring for the two-agent pipeline, with SQLite checkpointing for resume.

Flow:
  init_run -> load_data -> compile_catalogue -> plan_folds -> individual_run (Agent 1)
    -> select_group -> fold_step (Agent 2, loops over folds) -> group_finish (loops over groups)
    -> persist -> END
"""

from __future__ import annotations

import os
import sqlite3
from typing import Optional

from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph

from lgi.graph.nodes import Nodes
from lgi.graph.state import PipelineState


def build_graph(nodes: Nodes, checkpointer):
    g = StateGraph(PipelineState)
    g.add_node("init_run", nodes.init_run)
    g.add_node("load_data", nodes.load_data)
    g.add_node("compile_catalogue", nodes.compile_catalogue)
    g.add_node("plan_folds", nodes.plan_folds)
    g.add_node("individual_run", nodes.individual_run)
    g.add_node("select_group", nodes.select_group)
    g.add_node("fold_step", nodes.fold_step)
    g.add_node("group_finish", nodes.group_finish)
    g.add_node("persist", nodes.persist)

    g.add_edge(START, "init_run")
    g.add_edge("init_run", "load_data")
    g.add_edge("load_data", "compile_catalogue")
    g.add_edge("compile_catalogue", "plan_folds")
    g.add_edge("plan_folds", "individual_run")
    g.add_conditional_edges("individual_run", lambda s: "select_group" if s.get("groups") else "persist",
                            ["select_group", "persist"])
    g.add_edge("select_group", "fold_step")
    g.add_conditional_edges("fold_step", nodes.folds_remaining, ["fold_step", "group_finish"])
    g.add_conditional_edges("group_finish", nodes.groups_remaining, ["select_group", "persist"])
    g.add_edge("persist", END)
    return g.compile(checkpointer=checkpointer)


def open_checkpointer(path: str) -> SqliteSaver:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    return SqliteSaver(conn)


def thread_config(run_id: str) -> dict:
    return {"configurable": {"thread_id": run_id}}
