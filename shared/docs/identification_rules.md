# Identification rules: what the models must identify

This file defines what the project identifies for each stretch of road a vehicle drives, the allowed
values, where each label comes from, and the database table that stores the result for the front end.

Numbers quoted about the data were measured on 2026-09-30 (97 daily files, 440 884 records,
3 vehicles, OSM cache of 4 928 ways). Every threshold below is a starting value to tune, and must be
justified in the report (project §3.2 / §3.3).

## 1. Unit of identification

Everything is identified **per road segment**: a continuous stretch of one trip on the same road,
as produced by `road_segmentation_features.ipynb` (map matching + segmentation). One segment is one
row in the table.

A segment is only classified when it has at least 5 points, 200 m and 15 s (`ML_MIN_*` in the
notebook). Shorter segments are stored with their measurements, and every identified field is `NULL`.

## 2. What we identify

| # | Target | Values | Where the label comes from | How it is produced |
|---|---|---|---|---|
| 1 | Road group | `highway`, `arterial`, `local` | OSM `highway` tag (always present) | Deep learning (supervised) |
| 2 | Surface type | `paved`, `cobblestone`, `unpaved` | OSM `surface` tag (present on 39 % of ways) | Deep learning (supervised) |
| 3 | Road condition | `good`, `fair`, `poor` | No label exists (OSM `smoothness` is tagged on 0 ways) | Roughness index from vibration, then bucketed |
| 4 | Speed compliance | `within`, `over`, `far_over` | OSM `maxspeed` (12 % of ways) or legal default | Rule, no model |
| 5 | Traffic flow | `free`, `slow`, `congested` | Derived | Rule, no model |
| 6 | Anomaly | score 0–1 + flag | No label exists | Deep learning (unsupervised autoencoder) |

Any target can also be `unknown` (see rule R5).

### 2.1 Road group
- `highway` = OSM motorway, trunk (A*, IP, IC). `arterial` = primary, secondary. `local` = tertiary,
  residential, unclassified, living street, service.
- The fine OSM class is stored too (`road_class_osm`), but the model predicts the 3 groups so every
  class has enough segments.

### 2.2 Surface type
OSM `surface` values are grouped into three classes:

| Class | OSM `surface` values |
|---|---|
| `paved` | asphalt, concrete, paved |
| `cobblestone` | sett, paving_stones, cobblestone, unhewn_cobblestone |
| `unpaved` | unpaved, compacted, gravel, fine_gravel, dirt, ground, earth, sand, grass |

- Finer classes (asphalt vs concrete, gravel vs dirt) are not targets: the area has 2 concrete and
  7 dirt ways, too few to train or test.
- Only segments whose road has a `surface` tag are used for training and evaluation. Coverage is
  uneven: 100 % of motorways, about 60–75 % of primary/secondary/tertiary, 16 % of residential.
  The model is therefore trained mostly on main roads and applied to untagged local streets,
  which is where cobblestone and dirt are most common. Report this as a limitation.
- The accelerometer gives one X/Y/Z sample per record (about 1 per second while driving), not a
  vibration waveform. Expect `paved` vs the other two to be separable, and `cobblestone` vs
  `unpaved` to be hard.

### 2.3 Road condition
- There is no ground truth, so this is a **proxy**, and the front end must present it as an estimate.
- `roughness_index` (0–100) = spread of the accelerometer magnitude along the segment, computed only
  on points above 20 km/h, corrected for speed and standardised **per vehicle** (each vehicle has
  its own suspension and tracker mounting).
- `road_condition` compares a segment with other segments of the **same surface type**:
  `good` = lowest 60 % of roughness, `fair` = next 30 %, `poor` = top 10 %. A cobblestone street is
  not "poor" just because it is cobblestone.
- To turn this into a supervised target, someone has to label a sample of segments by hand.

### 2.4 Speed compliance
The limit is not predicted; it is looked up, then compared with the measured speed.

1. `speed_limit_kmh` = OSM `maxspeed` when tagged (`speed_limit_source = 'osm'`).
2. Otherwise the Portuguese default for light vehicles (`speed_limit_source = 'default'`):
   motorway 120, trunk 100, residential 50, living street 20, other roads 90.
3. Ramps (`*_link`) and unmatched segments with no tag: limit `NULL`, compliance `unknown`.

`maxspeed` is tagged on 99 % of motorways and 91 % of trunk roads but on under 10 % of everything
else, so most non-highway limits are defaults. The 90 default is wrong for untagged main roads that
cross a town (real limit 50): the notebook does not yet know whether a segment is inside a locality.
Until it does, the front end must label default limits as "estimated".

With a tolerance of 5 km/h for GNSS error:
- `within`: at most 10 % of the segment's driving time above limit + 5.
- `over`: more than 10 % of the time above limit + 5.
- `far_over`: more than 10 % of the time above limit + 20.

These bands are project choices, not the legal infraction classes.

### 2.5 Traffic flow
Uses `avg_speed_kmh / speed_limit_kmh` and the share of time stopped:
`free` ≥ 0.7, `slow` 0.4–0.7, `congested` < 0.4 or stopped more than 30 % of the time.
`unknown` when the limit is unknown.

### 2.6 Anomaly
An autoencoder is trained on the segment sequences; `anomaly_score` is its reconstruction error
scaled to 0–1, and `is_anomaly` is true above the 99th percentile of the training set. Device crash
events (IO 247) are stored separately as a count.

## 3. Rules

- **R1. Inputs are driving signals only.** Model inputs are the per-point channels `speed_kmh`,
  `accel_ms2`, `heading_change_deg`, `yaw_rate_dps`, `acc_x_mg`, `acc_y_mg`, `acc_z_mg`, `dt_s`
  (or the segment features built from them). `dt_s` is always included because sampling is irregular.
- **R2. No label leakage.** Never feed a model coordinates, road names, or OSM attributes
  (`maxspeed`, `lanes`, `surface`, `highway`). They belong to the label source.
- **R3. Split by trip.** Train/test splits are grouped by `session_id`; segments of one trip never
  sit on both sides (project §3.6). One vehicle produces 78 % of the records, so results are also
  reported per vehicle.
- **R4. A model is used only where there is something to learn.** Speed compliance and traffic flow
  are arithmetic on measured values and stay rule-based.
- **R5. `unknown` is a valid answer.** A prediction with confidence below 0.6 is shown as `unknown`.
  The raw prediction and its confidence are still stored.
- **R6. Prediction and reference are stored side by side.** `*_pred` is what the model says,
  `*_osm` is what OSM says (or `NULL`). OSM is never copied into `*_pred`.
- **R7. Every derived value says where it came from** (`speed_limit_source`, `model_version`).
- **R8. Privacy (project §8).** The table holds `vehicle_id` (`veh01`…), never the IMEI. Routes are
  confidential: the table and the front end are for the project demo only, not public.
- **R9. Units.** Times in UTC, speeds in km/h, distances in metres, fractions and confidences 0–1.

## 4. Database table

One row per road segment. PostgreSQL syntax. The comments are the description the front end can
show for each column.

```sql
CREATE TABLE road_segment (
    -- identity
    segment_id            TEXT PRIMARY KEY,       -- e.g. veh01_20260929_081412_seg003
    session_id            TEXT NOT NULL,          -- trip the segment belongs to; group rows by this to draw a trip
    vehicle_id            TEXT NOT NULL,          -- anonymous vehicle (veh01, veh02, ...), never the IMEI

    -- when and where
    start_utc             TIMESTAMPTZ NOT NULL,   -- first point of the segment (UTC; show in Europe/Lisbon)
    end_utc               TIMESTAMPTZ NOT NULL,   -- last point of the segment
    duration_s            REAL NOT NULL,          -- seconds spent on the segment
    distance_m            REAL NOT NULL,          -- metres driven on the segment
    n_points              INTEGER NOT NULL,       -- GPS records in the segment (few points = less reliable)
    road_name             TEXT,                   -- OSM street name, e.g. "Rua da Sofia"; NULL if unnamed
    road_ref              TEXT,                   -- OSM road number, e.g. "A1", "IC2", "N17"; NULL if none
    start_lat             DOUBLE PRECISION NOT NULL,
    start_lon             DOUBLE PRECISION NOT NULL,
    end_lat               DOUBLE PRECISION NOT NULL,
    end_lon               DOUBLE PRECISION NOT NULL,
    path                  JSONB NOT NULL,         -- [[lat, lon], ...] polyline to draw the segment on the map

    -- 1. road group
    road_group_pred       TEXT,                   -- model: highway | arterial | local; NULL if segment too short
    road_group_conf       REAL,                   -- model confidence 0-1; below 0.6 show "unknown"
    road_group_osm        TEXT,                   -- reference from OSM: highway | arterial | local; NULL if unmatched
    road_class_osm        TEXT,                   -- fine OSM class: motorway | trunk | primary | secondary | tertiary | local

    -- 2. surface type
    surface_type_pred     TEXT,                   -- model: paved | cobblestone | unpaved
    surface_type_conf     REAL,                   -- model confidence 0-1; below 0.6 show "unknown"
    surface_type_osm      TEXT,                   -- reference from OSM, same 3 values; NULL when OSM has no surface tag

    -- 3. road condition (estimate, no ground truth)
    roughness_index       REAL,                   -- 0 (smooth) to 100 (very rough), from vibration; NULL below 20 km/h
    road_condition        TEXT,                   -- good | fair | poor | unknown, relative to roads of the same surface

    -- 4. speed and speed limit
    avg_speed_kmh         REAL,                   -- distance / duration
    speed_p85_kmh         REAL,                   -- speed not exceeded 85 % of the time (operating speed)
    speed_max_kmh         REAL,                   -- highest speed on the segment
    speed_limit_kmh       REAL,                   -- limit used for the comparison; NULL if unknown
    speed_limit_source    TEXT,                   -- osm (tagged limit) | default (legal default, show as "estimated")
    over_limit_frac       REAL,                   -- share of driving time above limit + 5 km/h, 0-1
    max_over_limit_kmh    REAL,                   -- largest excess over the limit, km/h (0 if never above)
    speed_compliance      TEXT,                   -- within | over | far_over | unknown
    device_overspeed_events INTEGER,              -- overspeed events raised by the tracker itself (IO 255)

    -- 5. traffic flow
    stops_per_km          REAL,                   -- number of stops per km
    stop_time_frac        REAL,                   -- share of time stopped (< 3 km/h), 0-1
    traffic_flow          TEXT,                   -- free | slow | congested | unknown

    -- road shape (descriptive, not predicted)
    heading_change_per_km REAL,                   -- degrees of turning per km (higher = curvier road)
    grade_abs_mean_pct    REAL,                   -- mean absolute slope, % (higher = hillier road)

    -- 6. anomaly
    anomaly_score         REAL,                   -- 0 (typical) to 1 (very unusual segment)
    is_anomaly            BOOLEAN,                -- true when the score is above the training 99th percentile
    crash_events          INTEGER,                -- crash events raised by the tracker (IO 247)

    -- provenance
    model_version         TEXT NOT NULL,          -- version of the models/rules that produced this row
    processed_utc         TIMESTAMPTZ NOT NULL    -- when the row was computed
);

CREATE INDEX road_segment_session_idx ON road_segment (session_id);
CREATE INDEX road_segment_start_idx   ON road_segment (start_utc);
```

### Notes for the front end
- A `NULL` in a `*_pred`, `*_osm` or category column means "not available", never a class. Show "—".
- To show model quality, compare `*_pred` with `*_osm` where both exist (project §3.6 asks for
  examples of correct and incorrect results).
- Road condition and default speed limits are estimates and must be labelled as such.

## 5. Not yet in the notebook

- `surface` is already in the cached OSM tags but is not extracted into the segment table.
- Locality detection (inside/outside a town) for the default speed limit.
- Roughness index, compliance, traffic flow and the `path` polyline.
- The notebook text says 2 vehicles; the data now has 3.
