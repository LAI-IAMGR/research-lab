"""Does rain change what the models say? (optional check: `python pipeline.py weather`)

Rain per session comes from the Open-Meteo historical weather API (https://open-meteo.com/en/docs/historical-weather-api):
free, no key, hourly precipitation from ERA5 reanalysis for any coordinate, ~5 days behind real time. Free for
non-commercial use (< 10 000 calls/day; this check makes one call per 50 grid cells).

Only coarse locations leave the machine: each session is reduced to the centre of its 0.25 deg cell (~25 km) and
its hour. Answers are cached in shared/datasets/weather_cache/.

If rain made a road look worse, the road profile would have to leave rainy passes out, and weather would become
a model input here. Up to 2026-10-16 it did not (5 % of the sessions were in rain; rainy passes were "poor" in
37 % of the cases vs 39 % for dry passes on the same segment), so weather is display context: the API's job.
Re-run this check when the data covers a rainy season.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import ROAD_CONDITION, TRAFFIC_FLOW, PipelineConfig
from evaluation.benchmark import load_selection
from paths import Paths
from roads.profile import per_session_probabilities
from web_client import https_session

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
CELL_DEG = 0.25
RAIN_MM_PER_HOUR = 0.2          # below this, a wet road is unlikely
CELLS_PER_REQUEST = 50


def session_cells(points: pd.DataFrame) -> pd.DataFrame:
    """Median position and time of each session, reduced to its grid cell and hour (UTC)."""
    sessions = points.groupby("session_id").agg(lat=("latitude", "median"), lon=("longitude", "median"),
                                                timestamp_ms=("timestamp_ms", "median"))
    sessions["cell_lat"] = (sessions["lat"] / CELL_DEG).round() * CELL_DEG
    sessions["cell_lon"] = (sessions["lon"] / CELL_DEG).round() * CELL_DEG
    sessions["hour"] = pd.to_datetime(sessions["timestamp_ms"], unit="ms", utc=True).dt.floor("h").dt.tz_localize(None)
    return sessions[["cell_lat", "cell_lon", "hour"]]


def _hourly_rain(cells: pd.DataFrame, first_day: str, last_day: str, cache_dir: Path) -> pd.DataFrame:
    """Hourly precipitation of every cell between two days (one cached request per batch of cells)."""
    frames, http = [], https_session()
    for start in range(0, len(cells), CELLS_PER_REQUEST):
        batch = cells.iloc[start:start + CELLS_PER_REQUEST]
        params = {"latitude": ",".join(map(str, batch["cell_lat"])), "longitude": ",".join(map(str, batch["cell_lon"])),
                  "start_date": first_day, "end_date": last_day, "hourly": "precipitation", "timezone": "UTC"}
        cache = cache_dir / f"{hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]}.json"
        if not cache.exists():
            answer = http.get(ARCHIVE_URL, params=params, timeout=60)
            answer.raise_for_status()
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache.write_text(answer.text, encoding="utf-8")
        locations = json.loads(cache.read_text(encoding="utf-8"))
        locations = locations if isinstance(locations, list) else [locations]
        for location, (_, cell) in zip(locations, batch.iterrows()):
            frames.append(pd.DataFrame({"hour": pd.to_datetime(location["hourly"]["time"]),
                                        "precipitation_mm": location["hourly"]["precipitation"],
                                        "cell_lat": cell["cell_lat"], "cell_lon": cell["cell_lon"]}))
    return pd.concat(frames)


def session_rain(paths: Paths) -> pd.DataFrame:
    """Precipitation (mm in the session's hour) and a raining flag per session."""
    points = pd.read_parquet(paths.points_parquet, columns=["session_id", "latitude", "longitude", "timestamp_ms"])
    sessions = session_cells(points)
    cells = sessions[["cell_lat", "cell_lon"]].drop_duplicates()
    rain = _hourly_rain(cells, str(sessions["hour"].min().date()), str(sessions["hour"].max().date()),
                        paths.shared / "weather_cache")
    sessions = sessions.reset_index().merge(rain, on=["cell_lat", "cell_lon", "hour"], how="left").set_index("session_id")
    sessions["raining"] = sessions["precipitation_mm"] >= RAIN_MM_PER_HOUR
    return sessions


def rain_effect(paths: Paths, config: PipelineConfig) -> pd.Series:
    """Road condition of rainy passes vs dry passes over the same segments, and traffic in rain vs dry."""
    rain = session_rain(paths)["raining"]
    selected = load_selection(paths)
    road = pd.read_parquet(paths.assignments_file(ROAD_CONDITION, selected[ROAD_CONDITION]))
    classes = [c[2:] for c in road.columns if c.startswith("p_")]
    worst = classes[-1]                                     # "poor"
    passes = per_session_probabilities(road, classes).assign(raining=lambda p: p["session_id"].map(rain))
    comparable = passes.groupby("segment_id").filter(lambda g: g["raining"].any() and (~g["raining"]).sum() >= 2)
    dry = comparable[~comparable["raining"]].groupby("segment_id")[f"p_{worst}"].median()
    wet = comparable[comparable["raining"]].assign(dry=lambda w: w["segment_id"].map(dry))
    traffic = (pd.read_parquet(paths.assignments_file(TRAFFIC_FLOW, selected[TRAFFIC_FLOW]))
               .assign(raining=lambda t: t["session_id"].map(rain)))
    shares = pd.crosstab(traffic["raining"], traffic["predicted_class"], normalize="index")
    return pd.Series({
        "sessions": len(rain), "sessions_in_rain": int(rain.sum()),
        "segments_with_rainy_and_dry_passes": comparable["segment_id"].nunique(), "rainy_passes": len(wet),
        f"rainy_passes_{worst}": float((wet[f"p_{worst}"] > 0.5).mean()) if len(wet) else np.nan,
        f"dry_passes_{worst}_same_segments": float((wet["dry"] > 0.5).mean()) if len(wet) else np.nan,
        "traffic_mean_speed_dry_kmh": float(traffic.loc[~traffic["raining"], "mean_speed_kmh"].mean()),
        "traffic_mean_speed_rain_kmh": float(traffic.loc[traffic["raining"], "mean_speed_kmh"].mean()),
        **{f"traffic_share_{c}_dry_vs_rain": f"{shares.at[False, c]:.3f} / {shares.at[True, c]:.3f}"
           for c in shares.columns if True in shares.index and False in shares.index}})


def weather_check(paths: Paths, config: PipelineConfig) -> None:
    effect = rain_effect(paths, config)
    paths.results_dir.mkdir(parents=True, exist_ok=True)
    effect.to_frame("value").to_csv(paths.results_dir / "weather_check.csv")
    print(effect.to_string())
