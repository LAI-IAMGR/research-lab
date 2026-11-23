import pandas as pd
import pytest

from ingestion.raw_telemetry import RAW_COLUMNS, load_raw_telemetry

IMEI = 862272088542776


def record(timestamp_ms, imei=IMEI, session="s1", session_type="trip"):
    row = dict.fromkeys(RAW_COLUMNS, 0)
    row.update(imei=imei, timestamp_ms=timestamp_ms, speed_kmh=50, io_json="{}", session_id=session,
               session_type=session_type, device_name="Driver Name", session_note="private note")
    return row


def test_driver_names_and_notes_are_never_loaded(tmp_path):
    pd.DataFrame([record(1000)]).to_csv(tmp_path / "all_sessions_1.csv", index=False)
    records = load_raw_telemetry(tmp_path)
    assert "device_name" not in records.columns and "session_note" not in records.columns


def test_overlapping_exports_keep_each_reading_once(tmp_path):
    pd.DataFrame([record(1000), record(2000)]).to_csv(tmp_path / "all_sessions_1.csv", index=False)
    pd.DataFrame([record(2000), record(3000)]).to_csv(tmp_path / "all_sessions_2.csv", index=False)
    assert sorted(load_raw_telemetry(tmp_path)["timestamp_ms"]) == [1000, 2000, 3000]


def test_invalid_imeis_are_dropped(tmp_path):
    pd.DataFrame([record(1000), record(2000, imei=0)]).to_csv(tmp_path / "all_sessions_1.csv", index=False)
    assert list(load_raw_telemetry(tmp_path)["imei"]) == [IMEI]


def test_a_csv_without_the_session_columns_is_refused(tmp_path):
    pd.DataFrame([record(1000)]).drop(columns=["session_type"]).to_csv(tmp_path / "telemetry_old.csv", index=False)
    with pytest.raises(ValueError, match="missing columns"):
        load_raw_telemetry(tmp_path)


def test_an_empty_folder_says_where_to_put_the_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="session export"):
        load_raw_telemetry(tmp_path)
