"""Historical data loading, cleaning, validation and session-aware resampling.

Port of the Colab notebook logic in IL_running_ind_through_data.ipynb (CELL 3):
  * CSV files matched by a glob under the data folder, columns normalised, aliases applied
  * duplicate timestamps removed (keep first), invalid OHLC rows removed and counted
  * resampling aligned to 09:15 each day, candles never cross sessions,
    source minutes at or after square-off are excluded, and the final partial bar is
    truncated at square-off.
"""

from __future__ import annotations

import glob
import logging
import os
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)

COLUMN_ALIASES = {
    "datetime": "timestamp", "date_time": "timestamp", "date": "timestamp",
    "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume", "vol": "volume",
}
REQUIRED = ["timestamp", "open", "high", "low", "close"]
TIMEFRAME_MINUTES = {"1min": 1, "2min": 2, "5min": 5, "10min": 10, "15min": 15, "1h": 60, "4h": 240}


class DataError(RuntimeError):
    """Raised when data cannot be loaded or is unusable."""


@dataclass
class DataReport:
    source: str
    files: List[str] = field(default_factory=list)
    volume_missing: bool = False
    rows_raw: int = 0
    duplicates_removed: int = 0
    invalid_ohlc_removed: int = 0
    missing_value_rows_removed: int = 0
    rows_clean: int = 0
    first_timestamp: Optional[str] = None
    last_timestamp: Optional[str] = None
    years: List[int] = field(default_factory=list)
    sessions: int = 0
    bars_per_session_min: int = 0
    bars_per_session_median: float = 0.0
    bars_per_session_max: int = 0
    timeframe: str = ""
    bars_resampled: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------
# Reading and cleaning
# ---------------------------------------------------------------------------
def _normalise_columns(frame: pd.DataFrame) -> pd.DataFrame:
    frame = frame.copy()
    frame.columns = [str(c).strip().lower().replace(" ", "_") for c in frame.columns]
    rename = {k: v for k, v in COLUMN_ALIASES.items() if k in frame.columns and v not in frame.columns}
    return frame.rename(columns=rename)


def read_minute_csvs(folder: str, file_glob: str,
                     report: Optional[DataReport] = None) -> Tuple[pd.DataFrame, List[str], int]:
    """Read every CSV matching folder/file_glob. Returns (raw frame, files, raw row count)."""
    if not os.path.isdir(folder):
        raise DataError(
            f"Data folder not found: {folder!r}. Set data.folder in config/config.yaml to the "
            "folder that holds the NIFTY 1-minute CSV files."
        )
    paths = sorted(glob.glob(os.path.join(folder, file_glob), recursive=True))
    if not paths:
        raise DataError(f"No files match {os.path.join(folder, file_glob)!r}")
    parts, raw_rows = [], 0
    for path in paths:
        frame = _normalise_columns(pd.read_csv(path, low_memory=False))
        missing = [c for c in REQUIRED if c not in frame.columns]
        if missing:
            raise DataError(f"{os.path.basename(path)} is missing columns {missing}")
        if "volume" not in frame.columns:
            frame["volume"] = 0.0
            log.warning("%s has no volume column: VWAP/OBV/CMF/MFI/RVOL are NaN for this data",
                        os.path.basename(path))
            if report is not None:
                report.volume_missing = True
        raw_rows += len(frame)
        parts.append(frame[REQUIRED + ["volume"]])
        log.info("Loaded %s: %d rows", os.path.basename(path), len(frame))
    return pd.concat(parts, ignore_index=True), [os.path.basename(p) for p in paths], raw_rows


def clean_minute_bars(raw: pd.DataFrame, start_date: Optional[str], end_date: Optional[str],
                      report: DataReport) -> pd.DataFrame:
    """Coerce types, drop unusable rows, remove duplicates and invalid OHLC, apply date range."""
    df = raw.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    before = len(df)
    df = df.dropna(subset=REQUIRED)
    report.missing_value_rows_removed = before - len(df)
    df = df.sort_values("timestamp", kind="stable")
    dup_mask = df.duplicated("timestamp", keep="first")
    report.duplicates_removed = int(dup_mask.sum())
    df = df.loc[~dup_mask]
    bad = (
        (df[["open", "high", "low", "close"]] <= 0).any(axis=1)
        | (df["high"] < df[["open", "close", "low"]].max(axis=1))
        | (df["low"] > df[["open", "close", "high"]].min(axis=1))
    )
    report.invalid_ohlc_removed = int(bad.sum())
    df = df.loc[~bad]
    if start_date:
        df = df[df["timestamp"] >= pd.Timestamp(start_date)]
    if end_date:
        df = df[df["timestamp"] < pd.Timestamp(end_date) + pd.Timedelta(days=1)]
    df = df.reset_index(drop=True)
    if df.empty:
        raise DataError("No valid rows remain after cleaning and date filtering")
    report.rows_clean = len(df)
    report.first_timestamp = str(df["timestamp"].iloc[0])
    report.last_timestamp = str(df["timestamp"].iloc[-1])
    report.years = sorted(int(y) for y in df["timestamp"].dt.year.unique())
    return df


def _session_cutoff(day: pd.Series, hhmm: str) -> pd.Series:
    hh, mm = (int(x) for x in hhmm.split(":"))
    return pd.to_datetime(day) + pd.Timedelta(hours=hh, minutes=mm)


def resample_sessions(minute_bars: pd.DataFrame, timeframe: str, session_start: str,
                      square_off: str) -> pd.DataFrame:
    """Aggregate 1-minute bars into session-aligned bars of the requested timeframe.

    Buckets start at session_start + k*timeframe. Source minutes at/after square_off are
    dropped first. Each bar_end is min(bucket_start + timeframe, square_off), so the last
    bar of a session never extends past square-off.
    """
    if timeframe not in TIMEFRAME_MINUTES:
        raise DataError(f"Unsupported timeframe {timeframe!r}; choose from {list(TIMEFRAME_MINUTES)}")
    step = pd.Timedelta(minutes=TIMEFRAME_MINUTES[timeframe])
    df = minute_bars.copy()
    day = df["timestamp"].dt.normalize()
    cutoff = _session_cutoff(day, square_off)
    start = _session_cutoff(day, session_start)
    df = df[(df["timestamp"] < cutoff) & (df["timestamp"] >= start)].copy()
    if df.empty:
        raise DataError("No minute bars inside the session window")
    if step == pd.Timedelta(minutes=1):
        out = df[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)
        day_out = out["timestamp"].dt.normalize()
        out["bar_end"] = np.minimum((out["timestamp"] + step).to_numpy(),
                                    _session_cutoff(day_out, square_off).to_numpy())
        out["session"] = day_out.dt.date.to_numpy()
        return out
    offset_min = (df["timestamp"] - start.loc[df.index]).dt.total_seconds() // 60
    bucket_min = (offset_min // (step.total_seconds() / 60)) * (step.total_seconds() / 60)
    df["bucket"] = start.loc[df.index] + pd.to_timedelta(bucket_min, unit="m")
    df["session_day"] = day.loc[df.index]
    grouped = df.groupby(["session_day", "bucket"], sort=True)
    out = grouped.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"),
                      close=("close", "last"), volume=("volume", "sum")).reset_index()
    out = out.rename(columns={"bucket": "timestamp"})
    out["bar_end"] = np.minimum((out["timestamp"] + step).to_numpy(),
                                _session_cutoff(out["session_day"], square_off).to_numpy())
    out["session"] = out["session_day"].dt.date
    out = out.drop(columns=["session_day"]).sort_values("timestamp").reset_index(drop=True)
    return out[["timestamp", "open", "high", "low", "close", "volume", "bar_end", "session"]]


def session_stats(bars: pd.DataFrame, report: DataReport) -> None:
    counts = bars.groupby("session").size()
    report.sessions = int(counts.shape[0])
    report.bars_per_session_min = int(counts.min())
    report.bars_per_session_median = float(counts.median())
    report.bars_per_session_max = int(counts.max())
    report.bars_resampled = int(len(bars))


def load_bars(data_cfg: dict, backtest_cfg_session: dict = None) -> Tuple[pd.DataFrame, DataReport]:
    """Load, clean and resample according to the data section of config.yaml.

    data_cfg['source'] = 'csv' reads real files. 'synthetic' builds generated smoke-test data
    and is labelled as such in the report.
    """
    source = data_cfg.get("source", "csv")
    timeframe = data_cfg["timeframe"]
    session_start = data_cfg.get("session_start", "09:15")
    square_off = data_cfg.get("square_off_time", "15:00")
    report = DataReport(source=source, timeframe=timeframe)
    if source == "csv":
        raw, files, raw_rows = read_minute_csvs(data_cfg["folder"], data_cfg["file_glob"], report)
        report.files = files
        report.rows_raw = raw_rows
        minute = clean_minute_bars(raw, data_cfg.get("start_date"), data_cfg.get("end_date"), report)
    elif source == "synthetic":
        from lgi.data.synthetic import make_synthetic_minute_bars
        minute = make_synthetic_minute_bars(int(data_cfg.get("synthetic_days", 400)),
                                            int(data_cfg.get("synthetic_seed", 7)))
        report.files = ["SYNTHETIC (smoke-test data, not NIFTY)"]
        report.rows_raw = len(minute)
        minute = clean_minute_bars(minute, None, None, report)
    else:
        raise DataError(f"Unknown data.source {source!r}")
    bars = resample_sessions(minute, timeframe, session_start, square_off)
    session_stats(bars, report)
    return bars, report


def minute_bar_count_check(bars: pd.DataFrame) -> Dict[str, int]:
    """Quick consistency summary used by the data-validation node."""
    return {
        "bars": int(len(bars)),
        "non_increasing_timestamps": int((bars["timestamp"].diff().dt.total_seconds() <= 0).sum()),
        "bar_end_before_timestamp": int((bars["bar_end"] <= bars["timestamp"]).sum()),
    }
