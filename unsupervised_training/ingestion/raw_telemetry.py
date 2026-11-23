"""Load the server's session exports added by hand to shared/datasets/raw/.

The export (`all_sessions_<n>sess_<n>pts_<date>.csv`) has the raw telemetry columns of
shared/docs/telemetry_csv_fields.md plus the server's sessions: session_id, session_type (`trip` or `stop`, a
parked heartbeat), session_start_utc / session_end_utc, device_name and session_note. Exports are cumulative, so
several in the folder overlap; any *.csv with these columns is read and overlaps are removed.
"""

from pathlib import Path

import pandas as pd

RAW_COLUMNS = ("imei", "timestamp_ms", "priority", "latitude", "longitude", "altitude_m", "angle_deg",
               "satellites", "speed_kmh", "event_io_id", "io_json")
SESSION_COLUMNS = ("session_id", "session_type")
# device_name holds the drivers' real names and session_note free text: never read, so they cannot leak into any
# file or the API (the API only shows vehicle_id).
PRIVATE_COLUMNS = ("device_name", "session_note")
RECORD_KEY = ["imei", "timestamp_ms"]
IMEI_DIGITS = 15


def find_raw_files(raw_dir: Path) -> list[Path]:
    """Every CSV in the raw folder, in name order (so runs are reproducible)."""
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"no CSV files in {raw_dir}: add the server's session export there")
    return files


def read_raw_file(path: Path) -> pd.DataFrame:
    """One export, only the columns the pipeline needs (the private ones are never loaded)."""
    header = pd.read_csv(path, nrows=0).columns
    missing = [c for c in RAW_COLUMNS + SESSION_COLUMNS if c not in header]
    if missing:
        raise ValueError(f"{path.name} is not a session export: missing columns {missing}")
    return pd.read_csv(path, usecols=list(RAW_COLUMNS + SESSION_COLUMNS))


def has_valid_imei(imei: pd.Series) -> pd.Series:
    """IMEIs have 15 digits; anything else (e.g. 0) is a broken record, not a vehicle."""
    return imei.between(10 ** (IMEI_DIGITS - 1), 10 ** IMEI_DIGITS - 1)


def load_raw_telemetry(raw_dir: Path) -> pd.DataFrame:
    """All records of all exports, one row per reading.

    The tracker re-sends readings it buffered while offline (the same imei + timestamp_ms arriving again), and
    cumulative exports repeat each other: only the first copy of a reading is kept."""
    files = find_raw_files(raw_dir)
    records = pd.concat([read_raw_file(f) for f in files], ignore_index=True)
    n_read = len(records)
    valid = has_valid_imei(records["imei"])
    records = records[valid].drop_duplicates(RECORD_KEY).reset_index(drop=True)
    days = pd.to_datetime(records["timestamp_ms"], unit="ms", utc=True).dt.date
    trips = records.loc[records["session_type"] == "trip", "session_id"].nunique()
    print(f"raw: {len(files)} files, {n_read:,} records | {(~valid).sum():,} with an invalid IMEI and "
          f"{n_read - (~valid).sum() - len(records):,} repeated dropped | {records['imei'].nunique()} vehicles, "
          f"{trips} trips | {days.min()} to {days.max()}")
    return records
