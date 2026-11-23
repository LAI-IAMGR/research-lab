"""OpenStreetMap roads: download (Overpass, cached per tile), map matching and road segments.

Map matching gives every moving point the nearest road (within match_max_m), with a penalty when the car's
heading is not the road's bearing, so a viaduct over a motorway does not steal its points.

Road segments are fixed-length stretches along each OSM way (`<way id>:<index>`). Windows are cut from the start
of each trip, so two trips over the same road never produce the same windows; segments are what stays the same
across trips, and are the unit of the cross-session road profile.

Leakage warning: osm_* columns, refs and speed limits describe the road. They may be used for context (speed /
limit ratio), evaluation and grouping, never as a road condition input.
"""

import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from scipy.spatial import cKDTree

from config import OsmConfig, RuleLabelConfig
from web_client import https_session

EARTH_RADIUS_M = 6_371_000
NO_ROAD_REF = "?"           # point without a matched road
NEIGHBOUR_PIECES = 16       # candidate pieces checked per point (nearest piece midpoints)


class OverpassTiles:
    """Roads of one tile at a time, from the cache or the Overpass servers."""

    def __init__(self, cache_dir: Path, cfg: OsmConfig):
        self.cache_dir = cache_dir
        self.cfg = cfg
        self.http = https_session()
        self.working_server = 0     # the next tile starts on the last server that answered

    def tile_path(self, south: float, west: float) -> Path:
        return self.cache_dir / f"tile_{south}_{west}_{self.cfg.tile_deg}.json"

    def elements(self, i: int, j: int) -> list[dict]:
        """OSM ways of tile [i, i+1) x [j, j+1) in tile_deg units; downloaded only the first time."""
        south, west = round(i * self.cfg.tile_deg, 4), round(j * self.cfg.tile_deg, 4)
        path = self.tile_path(south, west)
        if not path.exists():
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(self._download(south, west), encoding="utf-8")
        return json.loads(path.read_text(encoding="utf-8"))["elements"]

    def _download(self, south: float, west: float) -> str:
        """Overpass answer for one tile. Public servers are often busy (429/504): wait and try the next one."""
        size = self.cfg.tile_deg
        query = (f'[out:json][timeout:180];way["highway"~"^({"|".join(self.cfg.highway_classes)})$"]'
                 f'({south},{west},{south + size},{west + size});out tags geom;')
        urls = self.cfg.overpass_urls
        for attempt in range(self.cfg.overpass_rounds * len(urls)):
            k = (self.working_server + attempt) % len(urls)
            server = urls[k].split("/")[2]
            print(f"\n    downloading tile {south}, {west} from {server}", end="", flush=True)
            try:
                answer = self.http.post(urls[k], data={"data": query}, timeout=self.cfg.overpass_timeout_s)
                if answer.status_code == 200 and answer.text.lstrip().startswith("{"):
                    self.working_server = k
                    return answer.text
                reason = f"HTTP {answer.status_code}"
            except requests.RequestException as error:
                reason = type(error).__name__
            wait_s = 10 * (attempt // len(urls) + 1)
            print(f"\n    {server}: {reason}, trying the next server in {wait_s} s", flush=True)
            time.sleep(wait_s)
        raise RuntimeError(f"Overpass did not answer for tile {south}, {west} after {self.cfg.overpass_rounds} "
                           f"rounds over {len(urls)} servers; run again later (finished tiles stay cached)")


def road_refs(tags: dict, highway_ref_pattern: str) -> list[str]:
    """'A 23;IP 6' -> ['A23', 'IP6'], the motorway ref first."""
    refs = [r.replace(" ", "").upper() for r in tags.get("ref", "").split(";") if r.strip()]
    return sorted(refs, key=lambda r: not re.match(highway_ref_pattern, r))


def tiles_around(points: pd.DataFrame, tile_deg: float) -> set[tuple[int, int]]:
    """Tiles with points, plus ~50 m of margin so a road just across a tile edge is not missed."""
    lat, lon = points["latitude"].round(3), points["longitude"].round(3)
    return {(int(np.floor((la + dla) / tile_deg)), int(np.floor((lo + dlo) / tile_deg)))
            for dla in (-5e-4, 5e-4) for dlo in (-5e-4, 5e-4) for la, lo in zip(lat, lon)}


def load_roads(points: pd.DataFrame, cache_dir: Path, cfg: OsmConfig,
               rules: RuleLabelConfig) -> tuple[pd.DataFrame, list[tuple]]:
    """Every OSM road near the points: (one row per way, [(way id, node lats, node lons), ...])."""
    source = OverpassTiles(cache_dir, cfg)
    tiles = sorted(tiles_around(points, cfg.tile_deg))
    roads, geometries = {}, []
    for n, tile in enumerate(tiles):
        print(f"\rOSM tile {n + 1}/{len(tiles)}", end="", flush=True)
        for element in source.elements(*tile):
            if element["id"] in roads or len(element.get("geometry", [])) < 2:
                continue
            tags = element.get("tags", {})
            refs = road_refs(tags, rules.highway_ref_pattern)
            oneway = (-1 if tags.get("oneway") == "-1" else
                      int(tags.get("oneway") in ("yes", "1", "true") or tags.get("junction") == "roundabout"
                          or tags.get("highway") == "motorway"))
            roads[element["id"]] = {"osm_highway": tags.get("highway"), "osm_ref": refs[0] if refs else "",
                                    "osm_refs": ";".join(refs), "osm_name": tags.get("name"),
                                    "osm_surface": tags.get("surface"), "osm_maxspeed": tags.get("maxspeed"),
                                    "oneway": oneway}
            geometries.append((element["id"], [g["lat"] for g in element["geometry"]],
                               [g["lon"] for g in element["geometry"]]))
    roads = pd.DataFrame.from_dict(roads, orient="index").rename_axis("osm_way")
    print(f"\n{len(roads):,} OSM roads in {len(tiles)} tiles")
    return roads, geometries


class RoadNetwork:
    """Every road as straight pieces of at most piece_length_m, in a local metric projection.

    The projection is equirectangular around the data (< 2 % error over Portugal). Positions along a way use the
    true length of each piece (corrected by its own latitude), so segment boundaries do not move when new data
    shifts the projection's centre.
    """

    def __init__(self, roads: pd.DataFrame, geometries: list[tuple], centre_latitude: float, cfg: OsmConfig):
        self.cfg = cfg
        self.lat0 = np.radians(centre_latitude)
        way_ids = np.array([g[0] for g in geometries])
        n_nodes = np.array([len(g[1]) for g in geometries])
        x, y = self.project(np.concatenate([g[1] for g in geometries]), np.concatenate([g[2] for g in geometries]))

        ## A PIECE STARTS AT EVERY NODE EXCEPT THE LAST NODE OF EACH WAY
        starts = np.ones(len(x), bool)
        starts[np.cumsum(n_nodes) - 1] = False
        a = np.flatnonzero(starts)
        x1, y1, x2, y2, way = x[a], y[a], x[a + 1], y[a + 1], np.repeat(way_ids, n_nodes - 1)

        ## SPLIT LONG EDGES SO THE NEAREST PIECE MIDPOINT IS A GOOD CANDIDATE FOR EVERY POINT
        parts = np.maximum(1, np.ceil(np.hypot(x2 - x1, y2 - y1) / cfg.piece_length_m)).astype(int)
        k = np.arange(parts.sum()) - np.repeat(np.cumsum(parts) - parts, parts)
        f0, f1 = k / np.repeat(parts, parts), (k + 1) / np.repeat(parts, parts)
        x1, y1, x2, y2, way = [np.repeat(v, parts) for v in (x1, y1, x2, y2, way)]
        x1, y1, x2, y2 = x1 + f0 * (x2 - x1), y1 + f0 * (y2 - y1), x1 + f1 * (x2 - x1), y1 + f1 * (y2 - y1)

        self.x1, self.y1, self.x2, self.y2, self.way = x1, y1, x2, y2, way
        self.oneway = roads["oneway"].reindex(way).to_numpy()
        ## BEARING OF EACH PIECE; oneway = -1 MEANS TRAFFIC GOES AGAINST THE NODE ORDER
        self.bearing = (np.degrees(np.arctan2(x2 - x1, y2 - y1)) + np.where(self.oneway == -1, 180, 0)) % 360
        self.length_m = self._true_length_m()
        self.offset_m = pd.Series(self.length_m).groupby(way).cumsum().to_numpy() - self.length_m
        self.tree = cKDTree(np.c_[(x1 + x2) / 2, (y1 + y2) / 2])

    def project(self, lat, lon) -> tuple[np.ndarray, np.ndarray]:
        return np.radians(lon) * EARTH_RADIUS_M * np.cos(self.lat0), np.radians(lat) * EARTH_RADIUS_M

    def _true_length_m(self) -> np.ndarray:
        """Piece length with the east-west scale of the piece's own latitude, not the projection centre's."""
        mid_lat = (self.y1 + self.y2) / 2 / EARTH_RADIUS_M
        dx = (self.x2 - self.x1) * np.cos(mid_lat) / np.cos(self.lat0)
        return np.hypot(dx, self.y2 - self.y1)

    def match(self, latitude: np.ndarray, longitude: np.ndarray, heading_deg: np.ndarray) -> pd.DataFrame:
        """Nearest road of each point: osm_way (NA when none), distance to it and position along the way."""
        cfg = self.cfg
        px, py = self.project(latitude, longitude)
        _, candidates = self.tree.query(np.c_[px, py], k=NEIGHBOUR_PIECES,
                                        distance_upper_bound=cfg.match_max_m + cfg.piece_length_m / 2)
        exists = candidates < len(self.x1)
        candidates = np.where(exists, candidates, 0)
        x1, y1 = self.x1[candidates], self.y1[candidates]
        dx, dy = self.x2[candidates] - x1, self.y2[candidates] - y1
        ## PROJECTION OF THE POINT ON EACH CANDIDATE PIECE (t = 0 AT ITS START, 1 AT ITS END)
        t = np.clip(((px[:, None] - x1) * dx + (py[:, None] - y1) * dy) / np.maximum(dx ** 2 + dy ** 2, 1e-9), 0, 1)
        distance = np.hypot(x1 + t * dx - px[:, None], y1 + t * dy - py[:, None])
        angle = np.abs((heading_deg[:, None] - self.bearing[candidates] + 180) % 360 - 180)
        angle = np.where(self.oneway[candidates] == 0, np.minimum(angle, 180 - angle), angle)  # two-way: any direction
        cost = np.where(exists & (distance <= cfg.match_max_m), distance + cfg.match_heading_m * angle / 90, np.inf)

        rows = np.arange(len(px))
        best = cost.argmin(axis=1)
        matched = np.isfinite(cost[rows, best])
        piece = candidates[rows, best]
        along_m = self.offset_m[piece] + t[rows, best] * self.length_m[piece]
        return pd.DataFrame({
            "osm_way": pd.Series(np.where(matched, self.way[piece], 0), dtype="Int64").mask(~matched),
            "osm_dist_m": np.where(matched, distance[rows, best], np.nan),
            "along_way_m": np.where(matched, along_m, np.nan)})


def segment_ids(osm_way: pd.Series, along_way_m: pd.Series, length_m: float) -> pd.Series:
    """'<way id>:<index>' of the length_m stretch of the way the point is on; NA without a road."""
    index = (along_way_m // length_m).astype("Int64")
    ids = osm_way.astype("string") + ":" + index.astype("string")
    return ids.where(osm_way.notna() & index.notna(), pd.NA)


def smooth_road_refs(points: pd.DataFrame, matched: pd.Series, min_run_m: float) -> pd.Series:
    """Main ref of each point's road ('' = road without ref, '?' = no road), without short noisy runs.

    A ref seen for less than min_run_m (junctions, viaducts, GPS noise) takes the previous ref of the session."""
    ref = pd.Series(np.where(matched, points["osm_ref"].fillna(""), NO_ROAD_REF), index=points.index)
    run = ((ref != ref.shift()) | (points["session_id"] != points["session_id"].shift())).cumsum()
    short = points.groupby(run)["dist_m"].transform("sum") < min_run_m
    ref = ref.mask(short)
    return ref.groupby(points["session_id"]).transform(lambda s: s.ffill().bfill()).fillna(NO_ROAD_REF)


def match_points_to_roads(points: pd.DataFrame, cache_dir: Path, osm: OsmConfig, rules: RuleLabelConfig,
                          segment_length_m: float) -> pd.DataFrame:
    """Moving points + their OSM road (osm_* columns), smoothed ref ('via') and road segment."""
    roads, geometries = load_roads(points, cache_dir, osm, rules)
    network = RoadNetwork(roads, geometries, centre_latitude=points["latitude"].mean(), cfg=osm)
    match = network.match(points["latitude"].to_numpy(), points["longitude"].to_numpy(),
                          points["angle_deg"].to_numpy())
    matched = match["osm_way"].notna().to_numpy()
    points = pd.concat([points, match.set_axis(points.index)], axis=1)
    points = points.join(roads.drop(columns="oneway"), on="osm_way")
    points["via"] = smooth_road_refs(points, matched, osm.min_ref_run_m)
    points["segment_id"] = segment_ids(points["osm_way"], points["along_way_m"], segment_length_m)
    print(f"{matched.mean():.1%} of the points on a road (median {np.nanmedian(points['osm_dist_m']):.1f} m away) | "
          f"{points['segment_id'].nunique():,} road segments of {segment_length_m:.0f} m")
    return points
