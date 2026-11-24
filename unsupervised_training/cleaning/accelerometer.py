"""Per-point signals for the road condition sequences: the accelerometer reduced to road vibration.

The raw accelerometer mixes gravity, the box's mounting, the driver's manoeuvres and the road. Each step below
removes one of them:
1. gravity + mounting: each axis minus its median over the session;
2. manoeuvres: each axis minus its per-session regression on the longitudinal acceleration (GPS speed) and the
   lateral one (speed x turn rate), at the point and at its neighbours. The regression also absorbs the unknown
   orientation of the box. In the 2nd full training the "poor" cluster followed curves almost as much as
   vibration; in the 5th, "poor" windows still turned ~3x more than "good" ones (see the neighbours below);
3. vehicle and speed: each axis divided by its IQR for the (vehicle, 20 km/h speed band), fitted on training
   sessions only, so different cars and speeds become comparable (with one scale per vehicle the first test
   clustered by speed: "good" at 84 km/h, "poor" at 38 km/h).
"""

import numpy as np
import pandas as pd

from config import RoadConditionCleaning

RAW_AXES = ["acc_x_mg", "acc_y_mg", "acc_z_mg"]
AXES = ["acc_dx", "acc_dy", "acc_dz"]
MANOEUVRES = ["accel_long_ms2", "acc_lat_ms2"]


def add_motion_signals(points: pd.DataFrame, cfg: RoadConditionCleaning) -> tuple[pd.DataFrame, pd.Series]:
    """Longitudinal acceleration, turn rate and lateral acceleration between consecutive points of a session.

    Returns (points sorted by session and time, regular-sampling flag). Steps longer than
    derivative_max_step_s give no derivative; only steps <= regular_sampling_max_step_s count as regular."""
    points = points.sort_values(["session_id", "timestamp_ms"]).reset_index(drop=True)
    by_session = points.groupby("session_id")
    step_s = by_session["timestamp_ms"].diff() / 1000
    points["step_s"] = step_s
    usable_step = (step_s > 0) & (step_s <= cfg.derivative_max_step_s)
    regular_step = (step_s > 0) & (step_s <= cfg.regular_sampling_max_step_s)

    points["accel_long_ms2"] = ((by_session["speed_kmh"].diff() / 3.6).div(step_s).where(usable_step)
                                .clip(-cfg.max_longitudinal_acceleration_ms2, cfg.max_longitudinal_acceleration_ms2))
    heading_change = (by_session["angle_deg"].diff() + 180) % 360 - 180
    points["yaw_dps"] = heading_change.div(step_s).where(usable_step & ~points["parado"])
    points["acc_lat_ms2"] = ((points["speed_kmh"] / 3.6 * np.deg2rad(points["yaw_dps"]))
                             .clip(-cfg.max_lateral_acceleration_ms2, cfg.max_lateral_acceleration_ms2))
    return points, regular_step


def manoeuvres_with_neighbours(points: pd.DataFrame, neighbour_points: int) -> pd.DataFrame:
    """The manoeuvre signals of each point and of the neighbour_points points before and after it (same session).

    Why the neighbours: GPS speed and heading are differences between two fixes, so they describe the step that
    ends at the point, half a step behind the accelerometer; and the box is shaken when the car enters and leaves
    a curve, not only in it. With the point's own value alone, those jolts stayed in the residual as "vibration"
    and made curvy roads look poor. A neighbour outside the session, or without a value, takes the point's own.
    `points` must be sorted by session and time (add_motion_signals does it)."""
    columns = {name: points[name] for name in MANOEUVRES}
    by_session = points.groupby("session_id")[MANOEUVRES]
    for distance in range(1, neighbour_points + 1):
        for side, shift in (("before", distance), ("after", -distance)):
            shifted = by_session.shift(shift)
            for name in MANOEUVRES:
                columns[f"{name}_{side}_{distance}"] = shifted[name].fillna(points[name])
    return pd.DataFrame(columns, index=points.index)


def remove_gravity_and_manoeuvres(points: pd.DataFrame, regular_step: pd.Series,
                                  cfg: RoadConditionCleaning) -> tuple[pd.DataFrame, pd.DataFrame]:
    """AXES = accelerometer minus gravity and minus the part explained by manoeuvres (with their neighbours).

    Only regularly sampled moving points above min_speed_kmh of sessions with at least min_points_for_manoeuvres
    of them get a value; the others stay NaN (they never enter a road condition sequence).
    Returns (points, share of each axis' variance explained by manoeuvres per session)."""
    points = points.copy()
    points[AXES] = (points[RAW_AXES] - points.groupby("session_id")[RAW_AXES].transform("median")).to_numpy()
    usable = (regular_step & ~points["parado"] & (points["speed_kmh"] >= cfg.min_speed_kmh)
              & points[AXES + MANOEUVRES].notna().all(axis=1))
    manoeuvres = manoeuvres_with_neighbours(points, cfg.manoeuvre_neighbour_points).loc[usable]
    residual = np.full((len(points), len(AXES)), np.nan)
    explained = []
    rows = points.loc[usable, ["vehicle_id"] + AXES]
    for _, session in rows.groupby(points.loc[usable, "session_id"]):
        if len(session) < cfg.min_points_for_manoeuvres:
            continue
        signals = manoeuvres.loc[session.index].to_numpy()
        design = np.column_stack([signals, np.ones(len(session))])
        axes = session[AXES].to_numpy()
        coefficients = np.linalg.lstsq(design, axes, rcond=None)[0]
        ## THE INTERCEPT (LAST COEFFICIENT) IS KEPT: EACH WINDOW IS CENTRED LATER
        session_residual = axes - signals @ coefficients[:-1]
        residual[session.index.to_numpy()] = session_residual            # the index is 0..n-1 (reset above)
        explained.append({"vehicle_id": session["vehicle_id"].iat[0],
                          **{a: 1 - session_residual[:, j].var() / max(axes[:, j].var(), 1e-9)
                             for j, a in enumerate(AXES)}})
    points[AXES] = residual
    return points, pd.DataFrame(explained)


def _iqr(values: pd.Series) -> float:
    return (values.quantile(0.75) - values.quantile(0.25)) or 1.0


def speed_band(speed_kmh: pd.Series, cfg: RoadConditionCleaning) -> pd.Series:
    return (speed_kmh // cfg.speed_band_kmh).clip(upper=cfg.last_speed_band).astype(int)


def fit_accelerometer_scales(points: pd.DataFrame, is_train: pd.Series,
                             cfg: RoadConditionCleaning) -> tuple[pd.DataFrame, pd.DataFrame]:
    """IQR of each axis per (vehicle, speed band) and per vehicle, on training sessions only.

    Bands with fewer than min_points_per_band points are left out and use the vehicle's scale."""
    base = points[is_train & ~points["parado"] & points[AXES].notna().all(axis=1)]
    per_vehicle = base.groupby("vehicle_id")[AXES].agg(_iqr)
    counts = base.groupby(["vehicle_id", "speed_band"]).size()
    per_band = base.groupby(["vehicle_id", "speed_band"])[AXES].agg(_iqr).loc[counts.index[counts >= cfg.min_points_per_band]]
    return per_band, per_vehicle


def apply_accelerometer_scales(points: pd.DataFrame, per_band: pd.DataFrame, per_vehicle: pd.DataFrame) -> pd.DataFrame:
    """Divide each axis by its (vehicle, band) scale, or the vehicle's when the band has none.

    A vehicle that was not in training has no scale: its axes become NaN and it gets no road condition."""
    unknown = sorted(set(points["vehicle_id"].dropna()) - set(per_vehicle.index))
    if unknown:
        print(f"WARNING: vehicles without an accelerometer scale from training (no road condition): {unknown}")
    scale = per_band.reindex(pd.MultiIndex.from_arrays([points["vehicle_id"], points["speed_band"]])).to_numpy()
    scale = np.where(np.isnan(scale), per_vehicle.reindex(points["vehicle_id"]).to_numpy(), scale)
    points = points.copy()
    points[AXES] = points[AXES] / scale
    return points


def add_jerk(points: pd.DataFrame, regular_step: pd.Series) -> pd.DataFrame:
    """Change of the scaled acceleration vector per second (regular steps only).

    Not a model input (it correlates ~0.5 with turning): kept to check the clusters do not follow it, and
    a point needs it to count as regularly sampled."""
    change = points.groupby("session_id")[AXES].diff()
    points = points.copy()
    points["jerk"] = np.sqrt((change ** 2).sum(axis=1, min_count=3)).div(points["step_s"]).where(regular_step)
    return points
