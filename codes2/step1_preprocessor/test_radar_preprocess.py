import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from step1_preprocessor import radar_preprocess


def test_parse_radar_filename_extracts_issue_valid_and_lead():
    issue_t, valid_t, lead_minutes = radar_preprocess.parse_radar_filename(
        "RR_FOR_BJ_FMP_202507220710_202507220640_5M_-30.tif"
    )

    assert issue_t == pd.Timestamp("2025-07-22 07:10")
    assert valid_t == pd.Timestamp("2025-07-22 06:40")
    assert lead_minutes == -30


def test_select_best_radar_uses_latest_non_future_issue():
    valid_t = pd.Timestamp("2025-07-22 07:00")
    candidates = [
        {"issue_time": pd.Timestamp("2025-07-22 06:40"), "valid_time": valid_t},
        {"issue_time": pd.Timestamp("2025-07-22 06:55"), "valid_time": valid_t},
        {"issue_time": pd.Timestamp("2025-07-22 07:10"), "valid_time": valid_t},
    ]

    assert radar_preprocess.select_best_radar_for_valid_time(candidates) is candidates[1]
    assert radar_preprocess.select_best_radar_for_valid_time([candidates[2]]) is None


def test_aggregate_requires_all_twelve_slots_and_preserves_nan():
    start = pd.Timestamp("2025-07-22 08:00")
    slots = {
        start + pd.Timedelta(minutes=5 * index): {
            "array": np.full((2, 2), index + 1, dtype=np.float32)
        }
        for index in range(12)
    }
    slots[start + pd.Timedelta(minutes=25)]["array"][0, 0] = np.nan

    hourly = radar_preprocess.aggregate_hourly_radar(slots)

    assert list(hourly) == [start]
    assert np.isnan(hourly[start][0, 0])
    assert hourly[start][1, 1] == 78
    del slots[start + pd.Timedelta(minutes=25)]
    assert radar_preprocess.aggregate_hourly_radar(slots) == {}


def test_process_reports_read_errors(monkeypatch):
    def fail_to_open(*args, **kwargs):
        raise OSError("template unreadable")

    monkeypatch.setattr(radar_preprocess.xr, "open_dataset", fail_to_open)

    result = radar_preprocess.process_single_radar_raw(
        "RR_FOR_BJ_FMP_202507220710_202507220700_5M_-10.tif",
        "template.nc",
        "EPSG:4490",
    )

    assert result["status"] == "read_error"
    assert result["path"].endswith(".tif")
    assert result["valid_time"] == pd.Timestamp("2025-07-22 07:00")
    assert "template unreadable" in result["error"]


def test_process_reports_unparseable_filenames():
    result = radar_preprocess.process_single_radar_raw(
        "unrecognized_radar_file.tif",
        "template.nc",
        "EPSG:4490",
    )

    assert result["status"] == "parse_error"
    assert "issueTime" in result["error"]


def test_audit_records_candidate_decisions_and_errors():
    complete_hour = pd.Timestamp("2025-07-22 07:00")
    valid_t = pd.Timestamp("2025-07-22 07:00")
    selected = {
        "issue_time": pd.Timestamp("2025-07-22 06:55"),
        "valid_time": valid_t,
        "path": "selected.tif",
    }
    results = [
        {
            "status": "processed",
            "issue_time": selected["issue_time"],
            "valid_time": valid_t,
            "lead_minutes": 5,
            "path": "selected.tif",
        },
        {
            "status": "processed",
            "issue_time": pd.Timestamp("2025-07-22 06:40"),
            "valid_time": valid_t,
            "lead_minutes": 20,
            "path": "older.tif",
        },
        {
            "status": "processed",
            "issue_time": pd.Timestamp("2025-07-22 07:10"),
            "valid_time": valid_t,
            "lead_minutes": -10,
            "path": "future.tif",
        },
        {"status": "read_error", "path": "broken.tif", "error": "OSError"},
    ]

    records = radar_preprocess.build_radar_audit_records(
        results, {valid_t: selected}, {complete_hour}
    )

    assert [record["status"] for record in records] == [
        "selected_complete_hour",
        "superseded_issue",
        "future_issue",
        "read_error",
    ]
    assert records[-1]["error"] == "OSError"

    incomplete_records = radar_preprocess.build_radar_audit_records(
        results[:1], {valid_t: selected}, set()
    )
    assert incomplete_records[0]["status"] == "selected_hour_incomplete"
    missing_slots = incomplete_records[0]["missing_hour_slots"].split(";")
    assert len(missing_slots) == 11
    assert "2025-07-22 07:00" not in missing_slots
