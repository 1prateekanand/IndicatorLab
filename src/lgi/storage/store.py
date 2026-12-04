"""Persistent experiment storage (SQLite) for run metadata, individual results and fold records.

Trade logs are CSV files under the run directory; this store keeps the structured records that
let an interrupted run resume without recomputing completed folds.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
from typing import Dict, List, Optional


class RunStore:
    def __init__(self, db_path: str, run_dir: str, run_id: str):
        self.run_id = run_id
        self.run_dir = run_dir
        self.trades_dir = os.path.join(run_dir, "trades")
        os.makedirs(self.trades_dir, exist_ok=True)
        os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, created TEXT, fingerprint TEXT,
                config_path TEXT, data_source TEXT, status TEXT, catalogue_hash TEXT);
            CREATE TABLE IF NOT EXISTS individual (
                run_id TEXT, strategy_id TEXT, payload TEXT,
                PRIMARY KEY (run_id, strategy_id));
            CREATE TABLE IF NOT EXISTS folds (
                run_id TEXT, grp TEXT, fold INTEGER, payload TEXT,
                PRIMARY KEY (run_id, grp, fold));
        """)
        run_columns = {row[1] for row in self.conn.execute("PRAGMA table_info(runs)")}
        if "catalogue_hash" not in run_columns:
            self.conn.execute("ALTER TABLE runs ADD COLUMN catalogue_hash TEXT")
        self.conn.commit()

    # ---- run metadata ----------------------------------------------------
    def register_run(self, fingerprint: str, config_path: str, data_source: str,
                     catalogue_hash: Optional[str] = None) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO runs "
            "(run_id, created, fingerprint, config_path, data_source, status, catalogue_hash) "
            "VALUES (?,?,?,?,?,?,?)",
            (self.run_id, dt.datetime.now().isoformat(timespec="seconds"), fingerprint,
             config_path, data_source, "RUNNING", catalogue_hash))
        self.conn.commit()

    def set_status(self, status: str) -> None:
        self.conn.execute("UPDATE runs SET status=? WHERE run_id=?", (status, self.run_id))
        self.conn.commit()

    def run_metadata(self) -> Optional[Dict]:
        row = self.conn.execute(
            "SELECT run_id, created, fingerprint, config_path, data_source, status, catalogue_hash "
            "FROM runs WHERE run_id=?",
            (self.run_id,)).fetchone()
        if row is None:
            return None
        keys = ["run_id", "created", "fingerprint", "config_path", "data_source", "status",
                "catalogue_hash"]
        return dict(zip(keys, row))

    # ---- individual results (Agent 1) -----------------------------------
    def save_individual(self, rows: List[Dict]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO individual VALUES (?,?,?)",
            [(self.run_id, str(r["Strategy"]), json.dumps(r, default=str)) for r in rows])
        self.conn.commit()

    def load_individual(self) -> List[Dict]:
        cur = self.conn.execute("SELECT payload FROM individual WHERE run_id=? ORDER BY strategy_id",
                                (self.run_id,))
        return [json.loads(p) for (p,) in cur.fetchall()]

    # ---- fold results (Agent 2) -----------------------------------------
    def has_fold(self, group: str, fold: int) -> bool:
        row = self.conn.execute("SELECT 1 FROM folds WHERE run_id=? AND grp=? AND fold=?",
                                (self.run_id, group, int(fold))).fetchone()
        return row is not None

    def save_fold(self, record: Dict) -> None:
        self.conn.execute("INSERT OR REPLACE INTO folds VALUES (?,?,?,?)",
                          (self.run_id, record["group"], int(record["fold"]),
                           json.dumps(record, default=str)))
        self.conn.commit()

    def load_folds(self, group: str) -> List[Dict]:
        cur = self.conn.execute(
            "SELECT payload FROM folds WHERE run_id=? AND grp=? ORDER BY fold", (self.run_id, group))
        return [json.loads(p) for (p,) in cur.fetchall()]

    def close(self) -> None:
        self.conn.close()
