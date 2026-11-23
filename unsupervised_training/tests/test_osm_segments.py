import numpy as np
import pandas as pd

from config import OsmConfig
from sessions.osm import RoadNetwork, segment_ids

# A straight north-south road of ~1.1 km (0.01 deg of latitude) and a parallel one 300 m east.
LAT0, LON0 = 40.0, -8.0
ROADS = pd.DataFrame({"oneway": [0, 0]}, index=pd.Index([111, 222], name="osm_way"))
GEOMETRIES = [(111, [LAT0, LAT0 + 0.01], [LON0, LON0]),
              (222, [LAT0, LAT0 + 0.01], [LON0 + 0.0035, LON0 + 0.0035])]


def test_points_match_the_nearest_road_and_their_position_along_it():
    network = RoadNetwork(ROADS, GEOMETRIES, centre_latitude=LAT0, cfg=OsmConfig())
    latitude = np.array([LAT0 + 0.002, LAT0 + 0.005, LAT0 + 0.005])
    longitude = np.array([LON0 + 0.00005, LON0, LON0 + 0.0035])
    match = network.match(latitude, longitude, heading_deg=np.array([0, 180, 0]))
    assert list(match["osm_way"]) == [111, 111, 222]
    ## 0.002 DEG OF LATITUDE IS ~222 M FROM THE ROAD'S FIRST NODE
    assert abs(match["along_way_m"].iloc[0] - 222.4) < 2


def test_points_far_from_every_road_get_none():
    network = RoadNetwork(ROADS, GEOMETRIES, centre_latitude=LAT0, cfg=OsmConfig())
    match = network.match(np.array([LAT0 + 0.005]), np.array([LON0 + 0.0015]), heading_deg=np.array([0]))
    assert match["osm_way"].isna().all() and match["along_way_m"].isna().all()


def test_segment_positions_do_not_depend_on_the_projection_centre():
    """New data moves the projection centre; segment boundaries must not move with it."""
    near = RoadNetwork(ROADS, GEOMETRIES, centre_latitude=LAT0, cfg=OsmConfig())
    far = RoadNetwork(ROADS, GEOMETRIES, centre_latitude=LAT0 + 1.5, cfg=OsmConfig())
    point = (np.array([LAT0 + 0.0071]), np.array([LON0]), np.array([0]))
    assert abs(near.match(*point)["along_way_m"].iloc[0] - far.match(*point)["along_way_m"].iloc[0]) < 0.5


def test_segment_ids_bin_the_position_along_the_way():
    ids = segment_ids(pd.Series([111, 111, pd.NA], dtype="Int64"), pd.Series([10.0, 450.0, np.nan]), 200)
    assert ids.iloc[0] == "111:0" and ids.iloc[1] == "111:2" and pd.isna(ids.iloc[2])
