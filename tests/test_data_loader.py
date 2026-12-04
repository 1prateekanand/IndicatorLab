import logging

import pandas as pd

from lgi.data.loader import load_bars


def test_missing_volume_is_reported_and_warned(tmp_path, caplog):
    pd.DataFrame({
        "timestamp": ["2024-01-02 09:15", "2024-01-02 09:16"],
        "open": [100.0, 101.0], "high": [101.0, 102.0],
        "low": [99.0, 100.0], "close": [100.5, 101.5],
    }).to_csv(tmp_path / "without_volume.csv", index=False)
    pd.DataFrame({
        "timestamp": ["2024-01-02 09:17"],
        "open": [102.0], "high": [103.0], "low": [101.0], "close": [102.5],
        "volume": [10.0],
    }).to_csv(tmp_path / "with_volume.csv", index=False)

    with caplog.at_level(logging.WARNING, logger="lgi.data.loader"):
        bars, report = load_bars({
            "source": "csv", "folder": str(tmp_path), "file_glob": "*.csv",
            "timeframe": "1min", "session_start": "09:15", "square_off_time": "15:00",
        })

    assert report.volume_missing is True
    assert report.rows_raw == 3
    assert bars["volume"].tolist() == [0.0, 0.0, 10.0]
    assert "without_volume.csv has no volume column: VWAP/OBV/CMF/MFI/RVOL are NaN for this data" \
        in caplog.text
