"""Leaderboards, data-quality report and final Markdown report.

Any run built on synthetic data carries a SYNTHETIC banner, and its numbers must not be read as
NIFTY results.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List

import pandas as pd

SYNTHETIC_BANNER = (
    "> **SYNTHETIC SMOKE-TEST DATA. NOT NIFTY. These numbers prove the pipeline runs and must not be "
    "reported as market performance.**"
)


def _is_synthetic(source: str) -> bool:
    return source == "synthetic"


COMBINED_COLUMNS = [
    "Group", "Fold", "Status", "Selected Members", "Indicator Count",
    "Selection Score (validation)", "Fit Score", "Combined Win Rate", "Profit Factor",
    "Net P&L (points)", "Total Trades", "Max Drawdown (points)", "Test Objective",
    "Train Start", "Train End", "Test Start", "Test End", "Stop Reason", "Trades File",
]


def build_combined_rows(fold_records: List[Dict]) -> List[Dict]:
    """One row per (group, fold) from the stored fold records.

    Metrics are out-of-sample (test window) for the subset frozen on that fold. Folds where no
    multi-indicator subset was selected are kept with blank metrics and their status, so the
    leaderboard shows every fold, not only the wins.
    """
    rows: List[Dict] = []
    for rec in sorted(fold_records, key=lambda r: (str(r.get("group")), int(r.get("fold", 0)))):
        window = rec.get("fold_window") or {}
        members = rec.get("members") or []
        test = rec.get("test") or {}
        row = {
            "Group": rec.get("group"),
            "Fold": rec.get("fold"),
            "Status": "SELECTED" if test else rec.get("status", ""),
            "Selected Members": " + ".join(members),
            "Indicator Count": len(members),
            "Selection Score (validation)": rec.get("selected_val"),
            "Fit Score": rec.get("selected_fit"),
            "Combined Win Rate": test.get("Win Rate"),
            "Profit Factor": test.get("Profit Factor"),
            "Net P&L (points)": test.get("Net P&L (points)"),
            "Total Trades": test.get("Total Trades"),
            "Max Drawdown (points)": test.get("Max Drawdown (points)"),
            "Test Objective": test.get("objective"),
            "Train Start": window.get("train_start_time"),
            "Train End": window.get("train_end_time"),
            "Test Start": window.get("test_start_time"),
            "Test End": window.get("test_end_time"),
            "Stop Reason": rec.get("stop_reason", ""),
            "Trades File": rec.get("test_trades_path") or "",
        }
        rows.append(row)
    return rows


def write_leaderboards(run_dir: str, individual: List[Dict], group_summaries: List[Dict],
                       fold_records: List[Dict]) -> List[str]:
    """Write individual, group and combined leaderboards as CSV plus one Excel workbook."""
    os.makedirs(run_dir, exist_ok=True)
    paths = []
    ind = pd.DataFrame(individual)
    if not ind.empty and "Profit Factor" in ind:
        ok = ind[ind["Status"].isin(["POSITIVE", "NEGATIVE"])].sort_values(
            "Profit Factor", ascending=False)
        ind = pd.concat([ok, ind.drop(ok.index)], ignore_index=True)
    grp_rows = []
    for g in group_summaries:
        row = {"Group": g["group"], "Folds": g["folds_total"], "Folds with selection": g["folds_with_selection"]}
        row.update(g["oos_stats"])
        grp_rows.append(row)
    grp = pd.DataFrame(grp_rows)

    combined = pd.DataFrame(build_combined_rows(fold_records), columns=COMBINED_COLUMNS)

    ind_csv = os.path.join(run_dir, "individual_leaderboard.csv")
    grp_csv = os.path.join(run_dir, "group_oos_leaderboard.csv")
    comb_csv = os.path.join(run_dir, "combined_leaderboard.csv")
    ind.to_csv(ind_csv, index=False)
    grp.to_csv(grp_csv, index=False)
    combined.to_csv(comb_csv, index=False)
    paths += [ind_csv, grp_csv, comb_csv]

    xlsx = os.path.join(run_dir, "leaderboards.xlsx")
    with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
        ind.to_excel(xw, sheet_name="individual", index=False)
        grp.to_excel(xw, sheet_name="group_oos", index=False)
        combined.to_excel(xw, sheet_name="combined", index=False)
    paths.append(xlsx)
    return paths


def write_data_quality(run_dir: str, data_report: Dict, extra: Dict) -> str:
    path = os.path.join(run_dir, "data_quality.md")
    lines = ["# Data quality report", ""]
    if _is_synthetic(data_report.get("source", "")):
        lines += [SYNTHETIC_BANNER, ""]
    lines.append("## Data source")
    for k, v in data_report.items():
        lines.append(f"- **{k}**: {v}")
    lines += ["", "## Pipeline data", ""]
    for k, v in extra.items():
        lines.append(f"- **{k}**: {v}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path


def write_final_report(run_dir: str, meta: Dict, individual: List[Dict],
                       group_summaries: List[Dict], folds_total: int) -> str:
    path = os.path.join(run_dir, "final_report.md")
    synthetic = _is_synthetic(meta.get("data_source", ""))
    lines = ["# LangGraphIndicator final report", ""]
    if synthetic:
        lines += [SYNTHETIC_BANNER, ""]
    lines += [
        f"- Run id: `{meta['run_id']}`",
        f"- Data source: `{meta['data_source']}`",
        f"- Config fingerprint: `{meta['fingerprint']}`",
        f"- Walk-forward folds: {folds_total}",
        "",
        "## Method",
        "- Agent 1 generates and backtests each eligible strategy on the full history. These results are "
        "reporting only and are never used for selection.",
        "- Agent 2 runs group-wise combination search per walk-forward fold. Selection uses only fit and "
        "validation slices. Each chosen subset is frozen, then tested once on the out-of-sample window.",
        "- Group results below are aggregated from out-of-sample test trades only.",
        "",
    ]
    counts: Dict[str, int] = {}
    for r in individual:
        counts[r["Status"]] = counts.get(r["Status"], 0) + 1
    lines += ["## Individual strategies (Agent 1, reporting only)", ""]
    lines += [f"- {k}: {v}" for k, v in sorted(counts.items())]
    lines += ["", "## Out-of-sample results by group (Agent 2)", ""]
    lines.append("| Group | Folds | Folds with selection | OOS trades | Win rate | Profit factor | Net P&L (points) | Max DD (points) |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for g in group_summaries:
        s = g["oos_stats"]
        wr = s["Win Rate"]
        pf = s["Profit Factor"]
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} |".format(
            g["group"], g["folds_total"], g["folds_with_selection"], s["Total Trades"],
            "n/a" if pd.isna(wr) else f"{wr:.3f}",
            "n/a" if pd.isna(pf) else (f"{pf:.3f}" if pf != float("inf") else "inf"),
            s["Net P&L (points)"], s["Max Drawdown (points)"]))
    lines += ["", "## Limitations", "",
              "- Results depend on the data supplied. Synthetic runs are smoke tests only.",
              "- Interpretation choices are documented in README.md.",
              "- Positive out-of-sample results are not a guarantee of future performance.", ""]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines))
    return path


def write_json(path: str, payload: Dict) -> str:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)
    return path
