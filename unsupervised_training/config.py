"""Every tunable constant of the pipeline, grouped by the step that uses it.

The cleaning constants shape the encoder's input. They are saved next to the trained model and checked again
at inference time, so new data always reaches the encoder in the scale it was trained with.
"""

from dataclasses import asdict, dataclass, field

ROAD_CONDITION = "road_condition"
TRAFFIC_FLOW = "traffic_flow"
TARGETS = (ROAD_CONDITION, TRAFFIC_FLOW)

# Class names the predictions use. The API (api/app/schemas/road.py) passes any name through, so a new class
# reaches the front end without an API change; only its description of the classes would need the new name.
ROAD_CONDITION_CLASSES = ("good", "fair", "poor")
TRAFFIC_FLOW_CLASSES = ("stopped", "stop_and_go", "slow", "urban_flow", "road_flow", "highway_flow")
UNKNOWN_CLASS = "unknown"


MODELS = ("ts2vec", "gru")      # the two encoders trained and benchmarked on every run


@dataclass(frozen=True)
class SessionConfig:
    """Trips are the server's `trip` sessions; this only decides what counts as moving inside them."""

    stopped_kmh: float = 3                  # at or below this the car is stopped (GPS noise at low speed)
    max_pause_s: int = 300                  # a longer pause inside a trip starts a new stretch: no window spans it


@dataclass(frozen=True)
class WindowConfig:
    """How each session is cut into windows (the rows the API serves)."""

    urban_max_kmh: float = 50               # smoothed speed up to here -> "urbano"
    road_max_kmh: float = 90                # up to here -> "estrada", above -> "autoestrada"
    length_m: dict = field(default_factory=lambda: {"urbano": 100, "estrada": 300, "autoestrada": 850})
    speed_smoothing_points: int = 5         # rolling median, so GPS noise does not flip the regime
    min_complete_fraction: float = 0.5      # windows shorter than this fraction of their length: completa = False


@dataclass(frozen=True)
class OsmConfig:
    """OpenStreetMap download (Overpass, cached per tile) and map matching."""

    tile_deg: float = 0.1
    overpass_urls: tuple = ("https://overpass-api.de/api/interpreter",          # tried in order
                            "https://overpass.private.coffee/api/interpreter",
                            "https://overpass.kumi.systems/api/interpreter")
    overpass_timeout_s: tuple = (15, 200)   # connect / answer
    overpass_rounds: int = 3                # rounds over all servers before giving up on a tile
    highway_classes: tuple = ("motorway", "trunk", "primary", "secondary", "tertiary", "unclassified",
                              "residential", "living_street", "service",
                              "motorway_link", "trunk_link", "primary_link", "secondary_link", "tertiary_link")
    match_max_m: float = 30                 # a point further than this from every road gets no road
    match_heading_m: float = 20             # cost (m) of 90 deg between car heading and road bearing (viaducts)
    piece_length_m: float = 40              # roads are split into straight pieces of at most this length
    min_ref_run_m: float = 200              # a ref seen for less than this is noise and takes the previous ref
    min_match_fraction: float = 0.6         # OSM-based rule labels need this share of matched points


@dataclass(frozen=True)
class RoadSegmentConfig:
    """Fixed-length stretches of road that stay the same across sessions (the unit of the road profile)."""

    length_m: float = 200                   # a road-condition sequence (8 points) covers ~70-270 m


@dataclass(frozen=True)
class RuleLabelConfig:
    """Rules of the first (supervised) approach. Kept only as reference columns for the API and evaluation."""

    highway_classes: tuple = ("motorway", "motorway_link", "trunk", "trunk_link")   # untagged surface = paved
    highway_ref_pattern: str = r"^A\d+$"    # A1, A23, ... (listed first among a road's refs)
    surface_classes: dict = field(default_factory=lambda: {
        **dict.fromkeys(["asphalt", "concrete", "paved", "concrete:plates", "concrete:lanes"], "paved"),
        **dict.fromkeys(["sett", "paving_stones", "cobblestone", "unhewn_cobblestone"], "cobblestone"),
        **dict.fromkeys(["unpaved", "compacted", "gravel", "fine_gravel", "dirt", "ground", "earth", "sand",
                         "grass"], "unpaved")})
    default_limits_kmh: dict = field(default_factory=lambda: {"motorway": 120, "trunk": 100, "residential": 50,
                                                              "living_street": 20})
    default_limit_other_kmh: float = 90     # every other class without maxspeed; *_link gets no limit
    maxspeed_zones: dict = field(default_factory=lambda: {"PT:urban": 50, "PT:rural": 90, "PT:motorway": 120,
                                                          "PT:trunk": 100})
    speed_tolerance_kmh: float = 5          # over_limit_frac / far_over_frac (API columns)
    far_over_kmh: float = 20
    flow_free_ratio: float = 0.7
    flow_slow_ratio: float = 0.4
    rough_min_kmh: float = 20
    rough_min_points: int = 3
    rough_speed_band_kmh: float = 20
    condition_good_percentile: float = 0.6
    condition_fair_percentile: float = 0.9
    anomaly_rough_percentile: float = 0.99


@dataclass(frozen=True)
class SplitConfig:
    """Train / validation split, by session so no trip is on both sides."""

    seed: int = 42
    validation_fraction: float = 0.2        # of the sessions of each vehicle


@dataclass(frozen=True)
class RoadConditionCleaning:
    """Road condition sequences: accelerometer points of each window."""

    points_per_sequence: int = 8            # every sequence has exactly this many points (the window's centre);
                                            # variable lengths made the first full training cluster by length
    min_speed_kmh: float = 20               # slower, the vibration barely depends on the road
    speed_band_kmh: float = 20              # accelerometer scaled per vehicle AND speed band
    last_speed_band: int = 6                # bands above 120 km/h join the last one
    min_points_per_band: int = 200          # (vehicle, band) with fewer training points uses the vehicle scale
    derivative_max_step_s: float = 5        # longest step to compute acceleration and turn rate
    regular_sampling_max_step_s: float = 2  # only points <= 2 s after the previous one (veh02 logs every 2-8 s)
    min_points_for_manoeuvres: int = 30     # points of a session needed to estimate the manoeuvre regression
    manoeuvre_neighbour_points: int = 1     # the regression also uses the manoeuvres this many points before and
                                            # after (GPS lags the accelerometer; curve entry/exit); 0 = old version
    max_turn_rate_std_dps: float | None = None   # windows turning more than this get no sequence (None = keep all);
                                                 # switch on only if results/explain_turning_bands.csv says so
    max_lateral_acceleration_ms2: float = 10
    max_longitudinal_acceleration_ms2: float = 8
    max_abs_z: float = 10                   # every continuous channel is clipped here after normalisation


@dataclass(frozen=True)
class TrafficCleaning:
    """Traffic sequences: fixed time windows on a 1 s grid, stops included."""

    window_s: int = 60                      # the professor suggested 30 s to 2 min
    step_s: int = 30                        # windows overlap by half
    max_interpolated_gap_s: int = 10        # longer holes stay masked
    min_valid_fraction: float = 0.7
    stopped_kmh: float = 3
    max_limit_ratio: float = 2.0            # speed / limit clipped here (noisy GPS, wrong limits)
    event_acceleration_ms2: float = 1.0     # |acceleration| above this counts as a start / brake (summary only)
    max_longitudinal_acceleration_ms2: float = 8
    max_abs_z: float = 10


@dataclass(frozen=True)
class RoadDataRule:
    """Which road segments have enough data to train on and to classify (and how to oversample them)."""

    min_sessions: int = 3                   # with 3+ sessions one bad session is outvoted by the median
    min_windows: int = 3
    oversampling_power: float = 0.5         # draw weight of a window = n_windows(segment) ** -power
    held_out_fraction: float = 0.2          # covered segments never used in training: the benchmark's test roads
    held_out_seed: int = 42
    recency_half_life_days: float | None = None   # None = every session counts the same (all-time profile);
                                                   # e.g. 90 = a session 90 days older counts half (roads change)


@dataclass(frozen=True)
class TrafficPatternConfig:
    """The traffic a road usually has, from all its sessions, at the finest time detail with enough sessions."""

    # Tried in this order; a window uses the first level whose (segment, slot) has min_sessions sessions.
    levels: tuple = (("segment_id", "day_type", "hour"), ("segment_id", "hour"), ("segment_id",))
    min_sessions: int = 3


@dataclass(frozen=True)
class TrainingConfig:
    """TS2Vec encoder, sized for intensive GPU training."""

    output_dim: int = 320                   # vector per window (as in the TS2Vec paper)
    hidden_dim: int = 128                   # twice the paper: 4-9 channels per step instead of 1
    depth: int = 8                          # dilated convolution blocks
    batch_size: int = 256                   # more windows per batch = more negatives in the instance contrast
    learning_rate: float = 1e-3             # cosine annealing down to learning_rate * min_learning_rate_fraction
    min_learning_rate_fraction: float = 0.01
    max_epochs: int = 300                   # early stopping usually stops before
    patience: int = 30                      # epochs without a better validation loss
    device: str = "cuda"                    # falls back to CPU when there is no GPU
    seed: int = 42
    resampling_max_gap_s: int = 8           # traffic: simulate a GPS logging every 1-8 s (veh02 does)
    resampling_probability: float = 0.5
    traffic_dropout_channels: tuple = ("rpm", "engine_load_pct", "speed_obd_kmh", "has_obd")  # veh01 has no OBD
    road_pair_weight: float = 0.5           # TS2Vec, road condition: weight of the same-segment-other-day loss
    road_pair_temperature: float = 0.1
    gru_hidden_dim: int = 128               # GRU autoencoder: per direction, 2 bidirectional layers
    gru_layers: int = 2
    gru_input_mask_probability: float = 0.2 # time steps hidden from the GRU encoder (it must rebuild them)


@dataclass(frozen=True)
class ClusteringConfig:
    """K-means over the encoder's vectors, naming and calibrated confidence."""

    k_min: int = 2                          # inertia / silhouette curve (results/figures/k_selection.png)
    k_max: int = 10
    # K is chosen among these by the consistency gain on folds of the training roads (clustering/k_selection.py).
    # Road condition: the API has 2 or 3 classes. Traffic: at least 6 (one per class), more so rare behaviour
    # (stopped windows, ~2 %) can get a centroid of its own.
    k_candidates: dict = field(default_factory=lambda: {ROAD_CONDITION: (2, 3), TRAFFIC_FLOW: tuple(range(6, 17))})
    selection_folds: int = 2                # training roads split by segment: fit on one part, score on the other
    n_init_search: int = 20
    n_init_final: int = 100
    stability_seeds: int = 5
    silhouette_sample: int = 10_000         # silhouette is O(n^2)
    stopped_window_min_fraction: float = 0.15   # a window "with stops" spends at least this much time stopped
    confidence_min: float = 0.5             # the API shows "unknown" below this (CONF_MIN); here only for reports
    perturbations: int = 10                 # perturbed encodings per validation window to calibrate confidence
    seed: int = 42


@dataclass(frozen=True)
class BenchmarkConfig:
    """How the model the API uses is chosen, per target, on the held-out segments."""

    max_nmi_vehicle: float = 0.15           # classes that follow the vehicle disqualify a model (and a K)
    preferred_on_tie: str = "ts2vec"


@dataclass(frozen=True)
class ExplainConfig:
    """What the clusters follow (evaluation/explain.py)."""

    ablation_windows: int = 5000            # covered windows encoded again once per shuffled channel
    permutation_repeats: int = 5            # shuffles per feature in the surrogate's importance
    tree_depth: int = 3                     # the readable tree: 8 leaves at most
    tree_min_leaf_windows: int = 50
    seed: int = 42


@dataclass(frozen=True)
class PipelineConfig:
    """The whole configuration, one group per step."""

    sessions: SessionConfig = field(default_factory=SessionConfig)
    windows: WindowConfig = field(default_factory=WindowConfig)
    osm: OsmConfig = field(default_factory=OsmConfig)
    segments: RoadSegmentConfig = field(default_factory=RoadSegmentConfig)
    rule_labels: RuleLabelConfig = field(default_factory=RuleLabelConfig)
    split: SplitConfig = field(default_factory=SplitConfig)
    road_condition: RoadConditionCleaning = field(default_factory=RoadConditionCleaning)
    traffic: TrafficCleaning = field(default_factory=TrafficCleaning)
    road_data: dict = field(default_factory=lambda: {ROAD_CONDITION: RoadDataRule(), TRAFFIC_FLOW: RoadDataRule()})
    traffic_pattern: TrafficPatternConfig = field(default_factory=TrafficPatternConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    clustering: ClusteringConfig = field(default_factory=ClusteringConfig)
    benchmark: BenchmarkConfig = field(default_factory=BenchmarkConfig)
    explain: ExplainConfig = field(default_factory=ExplainConfig)

    def input_shaping(self) -> dict:
        """The constants that decide what the encoder sees; inference refuses to run if they changed."""
        return {"road_condition": asdict(self.road_condition), "traffic": asdict(self.traffic),
                "segments": asdict(self.segments)}


CONFIG = PipelineConfig()
