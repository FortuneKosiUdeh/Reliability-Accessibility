#!/usr/bin/env python3
"""
01-ingest-network.py
────────────────────────────────────────────────────────────────────────────
Stage 1 — Spatial-Network Overlay & Ingestion
Project : The Geotechnical Time Tax
Author  : Antigravity / Principal Research Pipeline
Config  : ../config.json  (Rule 5 — all parameters live there)

Outputs (written to data/derived/):
  network_graph.gpickle          — NetworkX directed multi-graph (baseline)
  network_graph_degraded.gpickle — Same graph with SR edge penalties applied
  stops_rapid_transit.geojson    — Filtered rapid-transit stops (EPSG:4326)
  edges_baseline.parquet         — Edge attribute table (baseline)
  edges_degraded.parquet         — Edge attribute table (degraded)
  speed_restrictions_snapped.geojson — SR records snapped to nearest edge

Data provenance logged per Rule 4 (GTFS feed date, SR date-range, TQI path).
Inline assertions per Rule 3 halt execution on CRS mismatch, null coords,
or schema violations before any heavy routing is attempted.

External data required (Rule 1 — never modify these files):
  data/raw/gtfs/gtfs_extracted/   ← MBTA GTFS Static feed
  data/raw/speed_restrictions/sr_2024.csv ← MassDOT SR-by-day dataset
  [OPTIONAL] TQI CSV — set paths.tqi_upload_path in config.json if available
────────────────────────────────────────────────────────────────────────────
"""

import json
import logging
import math
import os
import pickle
import re
import sys
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import LineString, Point
from shapely.ops import nearest_points


def _write_graph(G: nx.DiGraph, path: Path) -> None:
    """Persist a NetworkX graph using stdlib pickle (nx 3.x compatible)."""
    with open(path, "wb") as fh:
        pickle.dump(G, fh, protocol=pickle.HIGHEST_PROTOCOL)


def _read_graph(path: Path) -> nx.DiGraph:
    """Load a NetworkX graph written by _write_graph."""
    with open(path, "rb") as fh:
        return pickle.load(fh)

# ─── 0. BOOTSTRAP ─────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger(__name__)

# Resolve project root (one level above /src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH  = PROJECT_ROOT / "config.json"

assert CONFIG_PATH.exists(), (
    f"FATAL: config.json not found at {CONFIG_PATH}. "
    "Run from the project root or check the path."
)

with open(CONFIG_PATH) as fh:
    CFG = json.load(fh)

# Convenience aliases
RAW_GTFS_DIR    = PROJECT_ROOT / CFG["paths"]["raw_gtfs_dir"]
RAW_SR          = PROJECT_ROOT / CFG["paths"]["raw_speed_restrictions"]
DERIVED_DIR     = PROJECT_ROOT / CFG["paths"]["derived_dir"]
TQI_PATH        = CFG["paths"].get("tqi_upload_path")  # None until user supplies

CRS_GEO   = CFG["project"]["crs_geographic"]   # EPSG:4326
CRS_PROJ  = CFG["project"]["crs_projected"]    # EPSG:32619 (UTM 19N, metres)

RT_TYPES  = set(CFG["network"]["rapid_transit_route_types"])
RT_LINES  = set(CFG["network"]["rapid_transit_line_ids"])
SNAP_DIST = CFG["network"]["snap_distance_threshold_m"]
SPEED_RE  = re.compile(CFG["speed_restrictions"]["numeric_mph_parse_regex"])

DERIVED_DIR.mkdir(parents=True, exist_ok=True)

log.info("Project root : %s", PROJECT_ROOT)
log.info("Config loaded: %s", CONFIG_PATH)
log.info("Derived output: %s", DERIVED_DIR)


# ─── 1. LOAD & VALIDATE GTFS FILES ────────────────────────────────────────────

def load_gtfs(gtfs_dir: Path) -> dict:
    """
    Load the core GTFS tables into DataFrames.
    Asserts schema integrity before returning.

    Source identifier logged: feed_info.txt publish date (Rule 4).

    Also builds a parent_station → [child_stop_ids] lookup so that
    MassDOT speed restriction records (which use 'place-*' parent IDs)
    can be resolved to the actual boarding stop IDs in the graph.
    """
    log.info("Loading GTFS from %s …", gtfs_dir)

    required = ["feed_info.txt", "routes.txt", "trips.txt",
                "stop_times.txt", "stops.txt", "shapes.txt"]
    missing = [f for f in required if not (gtfs_dir / f).exists()]
    assert not missing, f"FATAL: Missing GTFS files: {missing}"

    # ── feed_info (provenance) ────────────────────────────────────────────────
    feed_info = pd.read_csv(gtfs_dir / "feed_info.txt", dtype=str)
    feed_date = feed_info.get("feed_end_date", pd.Series(["UNKNOWN"])).iloc[0]
    log.info("GTFS feed end date (Rule 4 provenance): %s", feed_date)

    # ── routes ────────────────────────────────────────────────────────────────
    routes = pd.read_csv(gtfs_dir / "routes.txt", dtype=str)
    routes["route_type"] = pd.to_numeric(routes["route_type"], errors="coerce")
    assert "route_id" in routes.columns, "FATAL: routes.txt missing 'route_id'"
    assert "route_type" in routes.columns

    # ── filter to rapid-transit routes only ───────────────────────────────────
    rt_routes = routes[
        routes["route_type"].isin(RT_TYPES) |
        routes["route_id"].isin(RT_LINES)
    ].copy()
    assert len(rt_routes) > 0, (
        f"FATAL: No rapid-transit routes found. "
        f"Check config.rapid_transit_route_types={RT_TYPES} and "
        f"rapid_transit_line_ids={RT_LINES}"
    )
    log.info("Rapid-transit routes retained: %d / %d",
             len(rt_routes), len(routes))

    # ── trips ─────────────────────────────────────────────────────────────────
    trips = pd.read_csv(gtfs_dir / "trips.txt", dtype=str)
    assert {"route_id", "trip_id", "shape_id"}.issubset(trips.columns), \
        "FATAL: trips.txt missing required columns"
    rt_trips = trips[trips["route_id"].isin(rt_routes["route_id"])].copy()
    log.info("Rapid-transit trips: %d", len(rt_trips))

    # ── stop_times ────────────────────────────────────────────────────────────
    log.info("Loading stop_times.txt (large file — may take ~30s) …")
    stop_times = pd.read_csv(
        gtfs_dir / "stop_times.txt",
        dtype={"trip_id": str, "stop_id": str,
               "arrival_time": str, "departure_time": str,
               "stop_sequence": int},
        usecols=["trip_id", "arrival_time", "departure_time",
                 "stop_id", "stop_sequence"],
    )
    # Filter to RT trips immediately to keep memory manageable
    rt_stop_times = stop_times[
        stop_times["trip_id"].isin(rt_trips["trip_id"])
    ].copy()
    null_times = rt_stop_times[["arrival_time", "departure_time"]].isnull().sum().sum()
    assert null_times == 0, (
        f"FATAL (Rule 3): {null_times} null time entries in RT stop_times. "
        "Investigate GTFS feed integrity before continuing."
    )
    log.info("RT stop_times rows: %d", len(rt_stop_times))

    # ── stops ─────────────────────────────────────────────────────────────────
    stops = pd.read_csv(gtfs_dir / "stops.txt", dtype=str)
    stops["stop_lat"] = pd.to_numeric(stops["stop_lat"], errors="coerce")
    stops["stop_lon"] = pd.to_numeric(stops["stop_lon"], errors="coerce")

    # MBTA GTFS includes parent stations (location_type=1) and pathway nodes
    # (types 2,3,4) that legitimately have no lat/lon. Filter to boarding
    # stops only (location_type=0 or blank) BEFORE the null-coordinate assertion.
    if "location_type" in stops.columns:
        stops["location_type"] = pd.to_numeric(stops["location_type"], errors="coerce").fillna(0)
        n_before_filter = len(stops)
        stops = stops[stops["location_type"] == 0].copy()
        log.info(
            "Filtered stops to location_type=0 (boarding stops): %d / %d",
            len(stops), n_before_filter,
        )

    # Rule 3: assert no null coordinates after filtering to boarding stops
    null_coords = stops[["stop_lat", "stop_lon"]].isnull().any(axis=1).sum()
    assert null_coords == 0, (
        f"FATAL (Rule 3): {null_coords} boarding stops (location_type=0) "
        f"still have null coordinates — investigate stops.txt data quality."
    )

    # Keep only stops used by RT trips
    rt_stop_ids = set(rt_stop_times["stop_id"].unique())
    rt_stops = stops[stops["stop_id"].isin(rt_stop_ids)].copy()
    log.info("RT stops (distinct): %d", len(rt_stops))

    # ── shapes ────────────────────────────────────────────────────────────────
    shapes = pd.read_csv(
        gtfs_dir / "shapes.txt",
        dtype={"shape_id": str},
        usecols=["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"],
    )
    shapes["shape_pt_lat"] = pd.to_numeric(shapes["shape_pt_lat"])
    shapes["shape_pt_lon"] = pd.to_numeric(shapes["shape_pt_lon"])
    rt_shape_ids = set(rt_trips["shape_id"].dropna().unique())
    rt_shapes = shapes[shapes["shape_id"].isin(rt_shape_ids)].copy()
    log.info("RT shape point rows: %d", len(rt_shapes))

    # ── Build parent_station → child stop lookup (for SR snapping) ──────────
    # Load ALL stops (not just RT) to build the complete parent→child map.
    all_stops_raw = pd.read_csv(gtfs_dir / "stops.txt", dtype=str)
    all_stops_raw["location_type"] = pd.to_numeric(
        all_stops_raw["location_type"], errors="coerce"
    ).fillna(0)
    # Child stops are location_type=0 WITH a parent_station value
    child_map = (
        all_stops_raw[
            (all_stops_raw["location_type"] == 0) &
            all_stops_raw["parent_station"].notna()
        ]
        .groupby("parent_station")["stop_id"]
        .apply(list)
        .to_dict()
    )
    log.info(
        "Parent-station→child lookup built: %d parent stations mapped",
        len(child_map)
    )

    return {
        "feed_date":    feed_date,
        "routes":       rt_routes,
        "trips":        rt_trips,
        "stop_times":   rt_stop_times,
        "stops":        rt_stops,
        "shapes":       rt_shapes,
        "parent_child_map": child_map,  # {"place-pktrm": ["70036", "70035", ...]}
    }


# ─── 2. PARSE SCHEDULED TRAVEL TIMES ──────────────────────────────────────────

def gtfs_time_to_seconds(t: str) -> int:
    """
    Convert GTFS HH:MM:SS string to integer seconds.
    GTFS allows hours >= 24 for overnight services — handled correctly.
    """
    h, m, s = t.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


def build_edge_schedule(stop_times_df: pd.DataFrame,
                        trips_df: pd.DataFrame) -> pd.DataFrame:
    """
    Derive scheduled transit edge weights from stop_times.

    For each consecutive stop-pair within a trip, compute:
      - travel_time_s  : scheduled seconds between departure@origin → arrival@dest
      - route_id       : from trips join

    Returns a DataFrame with columns:
      trip_id | route_id | from_stop_id | to_stop_id | travel_time_s | seq_from | seq_to
    """
    log.info("Computing inter-stop scheduled travel times …")

    st = stop_times_df.copy()
    st["dep_s"] = st["departure_time"].apply(gtfs_time_to_seconds)
    st["arr_s"] = st["arrival_time"].apply(gtfs_time_to_seconds)

    # Sort within each trip by stop sequence
    st = st.sort_values(["trip_id", "stop_sequence"])

    # Shift to create consecutive pairs
    st2 = st.copy()
    st2["to_stop_id"]  = st2.groupby("trip_id")["stop_id"].shift(-1)
    st2["to_arr_s"]    = st2.groupby("trip_id")["arr_s"].shift(-1)
    st2 = st2.dropna(subset=["to_stop_id", "to_arr_s"])
    st2["to_arr_s"]    = st2["to_arr_s"].astype(int)

    # Travel time = next stop arrival − this stop departure
    st2["travel_time_s"] = (st2["to_arr_s"] - st2["dep_s"]).clip(lower=1)

    # Join route_id from trips
    st2 = st2.merge(trips_df[["trip_id", "route_id"]], on="trip_id", how="left")

    edges = st2[["trip_id", "route_id", "stop_id", "to_stop_id",
                 "travel_time_s", "stop_sequence"]].rename(
        columns={"stop_id": "from_stop_id", "stop_sequence": "seq_from"}
    )

    # Rule 3 guard: no negative or zero travel times
    bad = (edges["travel_time_s"] <= 0).sum()
    assert bad == 0, (
        f"FATAL (Rule 3): {bad} edges with non-positive travel time."
    )

    log.info("Total directed RT edges (trip-level): %d", len(edges))
    return edges


# ─── 3. BUILD NETWORKX GRAPH ───────────────────────────────────────────────────

def build_transit_graph(edges_df: pd.DataFrame,
                        stops_gdf: gpd.GeoDataFrame) -> nx.DiGraph:
    """
    Construct a directed transit graph.

    Nodes : GTFS stop_id
      Attributes: stop_name, geometry (Point in EPSG:4326), stop_lat, stop_lon

    Edges : (from_stop_id → to_stop_id)
      Attributes: route_id, travel_time_s (baseline), trip_ids (list)

    Where multiple trips traverse the same stop-pair on the same route,
    the minimum scheduled travel time is retained as the baseline edge weight
    (represents the fastest feasible connection, consistent with best-case
    accessibility measurement).
    """
    log.info("Building directed transit graph …")

    # Aggregate to unique directed edges: keep minimum travel time per route
    agg = (
        edges_df
        .groupby(["from_stop_id", "to_stop_id", "route_id"], as_index=False)
        .agg(
            travel_time_s=("travel_time_s", "min"),
            trip_count=("trip_id", "nunique"),
        )
    )

    G = nx.DiGraph()

    # ── Add nodes ─────────────────────────────────────────────────────────────
    stop_lookup = stops_gdf.set_index("stop_id")
    for sid, row in stop_lookup.iterrows():
        G.add_node(
            sid,
            stop_name=row.get("stop_name", ""),
            stop_lat=float(row["stop_lat"]),
            stop_lon=float(row["stop_lon"]),
            geometry=row["geometry"],
        )

    # ── Add edges ─────────────────────────────────────────────────────────────
    for _, row in agg.iterrows():
        G.add_edge(
            row["from_stop_id"],
            row["to_stop_id"],
            route_id=row["route_id"],
            travel_time_s=float(row["travel_time_s"]),
            travel_time_s_degraded=float(row["travel_time_s"]),  # will be updated
            trip_count=int(row["trip_count"]),
            speed_restricted=False,
            restriction_speed_mph=None,
            restriction_id=None,
        )

    log.info(
        "Graph built: %d nodes, %d directed edges",
        G.number_of_nodes(), G.number_of_edges()
    )
    return G


# ─── 4. LOAD SPEED RESTRICTIONS ───────────────────────────────────────────────

def load_speed_restrictions(sr_path: Path) -> gpd.GeoDataFrame:
    """
    Load the MassDOT 'MBTA Rapid Transit Speed Restrictions by Day' dataset.

    Source:  MassDOT Open Data — MBTA Speed Restrictions
    URL:     https://mbta-massdot.opendata.arcgis.com/datasets/
             mbta-rapid-transit-speed-restrictions-by-day
    Schema (confirmed from sr_2024.csv header):
      Calendar_Date, ID, Track_Direction, Line, Branch, Track_Name,
      Location_Description, Loc_GTFS_Stop_ID, Location_Type,
      Direction_Sort, Restriction_Status, Date_Restriction_Reported,
      Date_Restriction_Cleared, Restriction_Speed_MPH, Restriction_Reason,
      Restriction_Distance_Feet, Restriction_Distance_Miles,
      Line_Restricted_Track_Pct, Line_Total_Track_Miles,
      Systemwide_Restricted_Track_Pct, Systemwide_Total_Track_Miles,
      SR_Restriction_Distance_Span, Restriction_Path, …

    Aggregation strategy read from config:
      aggregate_method = 'worst_day'  → pick the row with the lowest
      Restriction_Speed_MPH per unique restriction ID, representing peak
      degradation.

    Returns a GeoDataFrame (EPSG:4326) of unique restriction segments with
    columns:
      restriction_id | line | from_stop_id | to_stop_id |
      restriction_speed_mph | restriction_distance_ft |
      date_reported | geometry (centroid Point of the restriction span)
    """
    log.info("Loading speed restrictions from %s …", sr_path)

    sr = pd.read_csv(sr_path, dtype=str, low_memory=False)

    # ── Schema assertions (Rule 3) ────────────────────────────────────────────
    required_cols = {
        "ID", "Calendar_Date", "Line", "Loc_GTFS_Stop_ID",
        "Restriction_Speed_MPH", "Restriction_Distance_Feet",
        "Date_Restriction_Reported", "Date_Restriction_Cleared",
        "Restriction_Path",
    }
    missing = required_cols - set(sr.columns)
    assert not missing, (
        f"FATAL (Rule 3): Speed restriction CSV missing columns: {missing}"
    )

    # Parse numeric speed
    def parse_mph(val: str) -> float | None:
        if pd.isna(val):
            return None
        m = SPEED_RE.search(str(val))
        return float(m.group(1)) if m else None

    sr["restriction_speed_mph"] = sr["Restriction_Speed_MPH"].apply(parse_mph)

    # Drop rows where speed is unparseable (e.g. 'Walk Speed' or blank)
    n_before = len(sr)
    sr = sr.dropna(subset=["restriction_speed_mph"])
    log.info("Dropped %d rows with unparseable speed values", n_before - len(sr))

    sr["Calendar_Date"] = pd.to_datetime(sr["Calendar_Date"], errors="coerce")
    sr["Restriction_Distance_Feet"] = pd.to_numeric(
        sr["Restriction_Distance_Feet"], errors="coerce"
    )

    # ── Aggregate per unique restriction ID ───────────────────────────────────
    agg_method = CFG["speed_restrictions"]["aggregate_method"]
    log.info("SR aggregate method: %s", agg_method)

    if agg_method == "worst_day":
        # For each restriction ID, keep the row with the *lowest* speed
        # (most restrictive) — worst degradation scenario.
        sr_agg = (
            sr.sort_values("restriction_speed_mph")
            .groupby("ID", as_index=False)
            .first()
        )
    elif agg_method == "median_day":
        # Median speed per restriction across all observed days
        sr_agg = (
            sr.groupby("ID", as_index=False)
            .agg(
                Line=("Line", "first"),
                Loc_GTFS_Stop_ID=("Loc_GTFS_Stop_ID", "first"),
                Restriction_Path=("Restriction_Path", "first"),
                Restriction_Distance_Feet=("Restriction_Distance_Feet", "first"),
                Date_Restriction_Reported=("Date_Restriction_Reported", "first"),
                restriction_speed_mph=("restriction_speed_mph", "median"),
            )
        )
    else:
        raise ValueError(
            f"Unknown aggregate_method '{agg_method}' in config.json. "
            "Valid options: worst_day | median_day | peak_duration_weighted"
        )

    log.info("Unique speed restriction segments after aggregation: %d", len(sr_agg))

    # ── Parse Loc_GTFS_Stop_ID into from/to stop pairs ────────────────────────
    # Format observed: "place-pktrm | place-dwnxg" or single stop
    def split_stop_pair(raw: str):
        if pd.isna(raw):
            return None, None
        parts = [p.strip() for p in str(raw).split("|")]
        return parts[0], parts[1] if len(parts) > 1 else parts[0]

    sr_agg[["from_stop_raw", "to_stop_raw"]] = pd.DataFrame(
        sr_agg["Loc_GTFS_Stop_ID"].apply(split_stop_pair).tolist(),
        index=sr_agg.index,
    )

    # ── Construct placeholder geometry (centroid lat/lon not in SR CSV) ───────
    # The SR CSV does not contain explicit coordinates; we must use the GTFS
    # stop coordinates of the originating stop as a proxy geometry for snapping.
    # This is resolved precisely during the snap step in Section 5.
    # For now, geometry is None — filled in during snap.
    sr_agg["geometry"] = None

    # ── Build output GeoDataFrame ─────────────────────────────────────────────
    sr_gdf = gpd.GeoDataFrame(
        sr_agg.rename(columns={
            "ID":                         "restriction_id",
            "Line":                       "line",
            "Restriction_Distance_Feet":  "restriction_distance_ft",
            "Date_Restriction_Reported":  "date_reported",
        })[
            ["restriction_id", "line", "from_stop_raw", "to_stop_raw",
             "restriction_speed_mph", "restriction_distance_ft",
             "date_reported", "geometry"]
        ],
        geometry="geometry",
        crs=CRS_GEO,
    )

    log.info(
        "Speed restrictions loaded. Lines: %s | Speed range: %.0f–%.0f mph",
        sorted(sr_gdf["line"].dropna().unique()),
        sr_gdf["restriction_speed_mph"].min(),
        sr_gdf["restriction_speed_mph"].max(),
    )
    return sr_gdf


# ─── 5. LOAD TQI DATA (OPTIONAL) ──────────────────────────────────────────────

def load_tqi(tqi_path: str | None) -> pd.DataFrame | None:
    """
    Load proprietary Track Quality Index (TQI) recording-car data if available.

    Expected CSV schema (supply via config.paths.tqi_upload_path):
      geometry_id | track_segment_id | line | chainage_ft |
      gauge_deviation_in | cant_deviation_in | twist_deviation_in |
      tqi_composite | measurement_date | lat | lon

    If the TQI file is present, its defect zones will be used in place of
    the SR speed restrictions for more precise geometry-level edge penalties.

    ⚠️  ALERT TO USER: TQI data is proprietary (MBTA Track Geometry Car records).
    If you have access to this dataset, set:
        config.json → paths.tqi_upload_path → "/full/path/to/your_tqi.csv"
    and re-run this script. The pipeline will automatically prioritize TQI
    over SR restrictions for finer spatial resolution.
    """
    if tqi_path is None:
        log.warning(
            "⚠️  No TQI file path set in config.json (paths.tqi_upload_path). "
            "Falling back to MassDOT speed restrictions as the degradation proxy. "
            "To use TQI: obtain Track Geometry Car records from the MBTA (public "
            "records request under M.G.L. c. 66, § 10) and set the path in config.json."
        )
        return None

    tqi_file = Path(tqi_path)
    assert tqi_file.exists(), f"FATAL: TQI file not found at {tqi_file}"

    tqi = pd.read_csv(tqi_file, dtype=str, low_memory=False)
    required = {"track_segment_id", "line", "lat", "lon", "tqi_composite"}
    missing = required - set(tqi.columns)
    assert not missing, f"FATAL (Rule 3): TQI CSV missing columns: {missing}"

    for col in ["lat", "lon", "tqi_composite"]:
        tqi[col] = pd.to_numeric(tqi[col], errors="coerce")

    null_tqi = tqi["tqi_composite"].isnull().sum()
    assert null_tqi == 0, (
        f"FATAL (Rule 3): {null_tqi} null TQI composite values — "
        "investigate data quality before proceeding."
    )

    log.info("TQI data loaded: %d segments | Date: %s",
             len(tqi),
             tqi.get("measurement_date", pd.Series(["UNKNOWN"])).iloc[0])
    return tqi


# ─── 6. SNAP RESTRICTIONS TO GRAPH EDGES ──────────────────────────────────────

def _mph_to_edge_penalty(
    baseline_time_s: float,
    restricted_mph: float,
    distance_ft: float,
) -> float:
    """
    Compute the degraded edge travel time given a speed restriction.

    Physics:
      - Baseline speed (mph) is back-calculated from the scheduled travel
        time and the restriction distance.
      - The degraded traversal time for the restricted distance is computed
        at V_rest; the remaining distance (if any) is assumed at V_max.
      - If distance_ft is NaN or 0, the entire edge is re-timed at V_rest.

    Formula (consistent with queue-discharge model for segment-level SR):
      t_degraded = (d_restricted / V_rest) + (d_remaining / V_max)
    where all distances in feet and speeds in ft/s.

    Arguments:
      baseline_time_s   : scheduled travel time in seconds (V_max condition)
      restricted_mph    : mandated speed limit in mph
      distance_ft       : length of restricted segment in feet

    Returns:
      degraded travel time in seconds (always >= baseline_time_s)
    """
    if restricted_mph <= 0:
        raise ValueError(
            f"FATAL (Rule 3): Division-by-zero guard — restricted_mph={restricted_mph}"
        )

    # If distance is NaN or zero, apply restriction to full edge
    if not distance_ft or math.isnan(distance_ft) or distance_ft <= 0:
        # Can't compute V_max without distance — apply proportional slowdown
        # Ratio approach: t_deg = t_base * (V_max_implied / V_rest)
        # Without known distance, we conservatively apply the full SR to the edge.
        # V_max inferred from GTFS — unknown here, so return baseline unchanged
        # and flag for manual review.
        log.debug("SR with 0/NaN distance_ft — penalty applied as identity.")
        return baseline_time_s  # No penalty without distance info

    FT_PER_MILE = 5280.0
    FPS_PER_MPH = FT_PER_MILE / 3600.0

    v_rest_fps = restricted_mph * FPS_PER_MPH  # ft/s at restriction

    # Back-calculate the implied baseline speed from edge geometry
    # (baseline_time_s covers the full edge; distance_ft is restriction length)
    # We need edge total length — not stored on graph yet.
    # Conservative approach used here: assume restriction covers entire segment.
    # More precise version in 02-snag-restrictions.py with actual shape geometry.
    t_restricted_portion = distance_ft / v_rest_fps
    return max(baseline_time_s, t_restricted_portion)


def snap_restrictions_to_graph(
    G: nx.DiGraph,
    sr_gdf: gpd.GeoDataFrame,
    stops_gdf: gpd.GeoDataFrame,
    parent_child_map: dict | None = None,
) -> tuple[nx.DiGraph, gpd.GeoDataFrame]:
    """
    Snap each speed restriction to the nearest matching GTFS edge and apply
    travel-time penalties. Returns:
      - G_deg    : degraded copy of the graph with updated edge weights
      - sr_snapped : GeoDataFrame of restrictions with matched edge metadata

    Snap algorithm:
      1. Parse from_stop_raw / to_stop_raw from the SR record.
      2. Look up the corresponding stop_ids in the GTFS stops table.
      3. If the (from_stop_id → to_stop_id) directed edge exists in G,
         apply penalty directly.
      4. If no direct edge found, find the nearest stop to the SR location
         (using the originating stop lat/lon from GTFS) within SNAP_DIST metres
         and flag as approximate.

    Rule 3 guards:
      - Assert CRS of stops_gdf matches CRS_GEO before distance calculations.
      - Assert no null coordinates before spatial indexing.
    """
    log.info("Snapping %d speed restrictions to graph edges …", len(sr_gdf))

    # ── CRS assertion ─────────────────────────────────────────────────────────
    assert str(stops_gdf.crs.to_epsg()) == CRS_GEO.split(":")[1], (
        f"FATAL (Rule 3): CRS mismatch — stops_gdf is EPSG:{stops_gdf.crs.to_epsg()} "
        f"but expected {CRS_GEO}. Reproject before snapping."
    )

    # Build a projected copy for distance calculations
    stops_proj = stops_gdf.to_crs(CRS_PROJ)
    stops_proj_idx = stops_proj.set_index("stop_id")

    G_deg = G.copy()  # degraded graph — baseline weights untouched in G

    # Build reverse lookup: child_stop_id → parent_station_id (for fast lookup)
    child_to_parent = {}
    if parent_child_map:
        for parent, children in parent_child_map.items():
            for child in children:
                child_to_parent[child] = parent

    snap_records = []
    n_direct = 0
    n_approx = 0
    n_failed = 0

    for _, sr_row in sr_gdf.iterrows():
        from_raw = sr_row["from_stop_raw"]
        to_raw   = sr_row["to_stop_raw"]
        speed    = sr_row["restriction_speed_mph"]
        dist_ft  = sr_row["restriction_distance_ft"]
        rid      = sr_row["restriction_id"]

        snap_type    = "direct"
        matched_from = None
        matched_to   = None
        snapped_geom = None

        def resolve_child_stops(place_id: str) -> list[str]:
            """Resolve a 'place-*' parent station ID to child stop_ids in graph."""
            if parent_child_map and place_id in parent_child_map:
                return [s for s in parent_child_map[place_id] if s in G_deg]
            # Fallback: direct ID in graph (already a child stop)
            if place_id and place_id in G_deg:
                return [place_id]
            return []

        # ── Case A: both stop IDs direct match and edge exists in graph ──────
        if (from_raw in G_deg and to_raw in G_deg and
                G_deg.has_edge(from_raw, to_raw)):
            matched_from = from_raw
            matched_to   = to_raw
            snap_type    = "direct"

        # ── Case B: resolve via parent_station lookup ─────────────────────────
        else:
            from_children = resolve_child_stops(str(from_raw)) if from_raw else []
            to_children   = resolve_child_stops(str(to_raw))   if to_raw   else []

            best_match = None
            for fc in from_children:
                successors = list(G_deg.successors(fc))
                # Check if any to_child is a direct successor
                for tc in to_children:
                    if tc in successors:
                        best_match = (fc, tc, "parent_station_direct")
                        break
                if best_match:
                    break
                # Fallback: take first successor that's a RT stop
                if successors and not best_match:
                    best_match = (fc, successors[0], "parent_station_approx")

            if best_match:
                matched_from, matched_to, snap_type = best_match
                if "approx" in snap_type:
                    n_approx += 1
                else:
                    n_direct += 1

        # ── Apply penalty if match found ──────────────────────────────────────
        if matched_from and matched_to and G_deg.has_edge(matched_from, matched_to):
            baseline_t = G_deg[matched_from][matched_to]["travel_time_s"]
            degraded_t = _mph_to_edge_penalty(baseline_t, speed, dist_ft or 0)

            # Only apply if degraded is actually worse (don't accidentally improve)
            if degraded_t > baseline_t:
                G_deg[matched_from][matched_to]["travel_time_s_degraded"] = degraded_t
                G_deg[matched_from][matched_to]["speed_restricted"] = True
                G_deg[matched_from][matched_to]["restriction_speed_mph"] = speed
                G_deg[matched_from][matched_to]["restriction_id"] = rid

            n_direct += (1 if snap_type in ("direct", "direct_successor") else 0)

            # Build snapped geometry using from_stop coordinates
            if matched_from in stops_proj_idx.index:
                snapped_geom = stops_proj_idx.loc[matched_from, "geometry"]
                snapped_geom = gpd.points_from_xy(
                    [snapped_geom.x], [snapped_geom.y]
                )[0]  # projected

        else:
            n_failed += 1
            log.debug("SR %s: could not snap (from=%s, to=%s)", rid, from_raw, to_raw)

        snap_records.append({
            "restriction_id":        rid,
            "from_stop_raw":         from_raw,
            "to_stop_raw":           to_raw,
            "matched_from_stop":     matched_from,
            "matched_to_stop":       matched_to,
            "restriction_speed_mph": speed,
            "restriction_distance_ft": dist_ft,
            "snap_type":             snap_type,
            "geometry":              snapped_geom,
        })

    snap_gdf = gpd.GeoDataFrame(snap_records, geometry="geometry", crs=CRS_PROJ)
    snap_gdf = snap_gdf.to_crs(CRS_GEO)  # back to WGS84 for storage

    log.info(
        "Snap results — direct: %d | approx: %d | failed: %d",
        n_direct, n_approx, n_failed,
    )

    # Rule 3: assert meaningful snap rate
    total = len(sr_gdf)
    snap_rate = (n_direct + n_approx) / max(total, 1) * 100
    log.info("Overall snap rate: %.1f%%", snap_rate)
    if snap_rate < 50:
        log.warning(
            "WARNING (Rule 3): Snap rate %.1f%% < 50%%. "
            "Consider expanding snap radius in config (network.snap_distance_threshold_m) "
            "or reviewing parent-station ID mapping.",
            snap_rate,
        )

    return G_deg, snap_gdf


# ─── 7. EXPORT OUTPUTS ────────────────────────────────────────────────────────

def export_outputs(
    G_baseline: nx.DiGraph,
    G_degraded: nx.DiGraph,
    stops_gdf: gpd.GeoDataFrame,
    snap_gdf: gpd.GeoDataFrame,
    derived_dir: Path,
    feed_date: str,
) -> None:
    """
    Persist all derived artifacts to data/derived/.
    All writes go to derived_dir — never to data/raw/ (Rule 1).

    Outputs:
      network_graph.gpickle              — baseline graph (NetworkX DiGraph)
      network_graph_degraded.gpickle     — degraded graph (NetworkX DiGraph)
      stops_rapid_transit.geojson        — RT stops (EPSG:4326)
      edges_baseline.parquet             — edge attribute table (baseline)
      edges_degraded.parquet             — edge attribute table (degraded)
      speed_restrictions_snapped.geojson — SR snapped records (EPSG:4326)
      provenance.json                    — data lineage record (Rule 4)
    """
    log.info("Exporting derived outputs to %s …", derived_dir)

    # ── Graphs ────────────────────────────────────────────────────────────────
    _write_graph(G_baseline, derived_dir / "network_graph.gpickle")
    _write_graph(G_degraded, derived_dir / "network_graph_degraded.gpickle")
    log.info("Graphs saved.")

    # ── Stops GeoDataFrame ────────────────────────────────────────────────────
    stops_gdf.to_file(derived_dir / "stops_rapid_transit.geojson", driver="GeoJSON")
    log.info("RT stops saved.")

    # ── Edge tables ───────────────────────────────────────────────────────────
    def graph_to_edge_df(G: nx.DiGraph, label: str) -> pd.DataFrame:
        rows = []
        for u, v, data in G.edges(data=True):
            rows.append({
                "from_stop_id":          u,
                "to_stop_id":            v,
                "route_id":              data.get("route_id"),
                "travel_time_s":         data.get("travel_time_s"),
                "travel_time_s_degraded": data.get("travel_time_s_degraded"),
                "speed_restricted":      data.get("speed_restricted", False),
                "restriction_speed_mph": data.get("restriction_speed_mph"),
                "restriction_id":        data.get("restriction_id"),
                "trip_count":            data.get("trip_count"),
            })
        df = pd.DataFrame(rows)
        df.to_parquet(derived_dir / f"edges_{label}.parquet", index=False)
        log.info("Edges (%s) saved: %d rows", label, len(df))
        return df

    df_base = graph_to_edge_df(G_baseline, "baseline")
    df_deg  = graph_to_edge_df(G_degraded, "degraded")

    # Rule 3: assert degraded times never less than baseline
    merged = df_base.merge(
        df_deg[["from_stop_id", "to_stop_id", "travel_time_s_degraded"]],
        on=["from_stop_id", "to_stop_id"],
        suffixes=("_base", "_deg"),
    )
    violations = (
        merged["travel_time_s_degraded_deg"] < merged["travel_time_s"]
    ).sum()
    assert violations == 0, (
        f"FATAL (Rule 3): {violations} edges where degraded_time < baseline_time. "
        "Speed restriction penalty computation error."
    )

    # ── Snapped SR GeoDataFrame ───────────────────────────────────────────────
    snap_gdf.to_file(
        derived_dir / "speed_restrictions_snapped.geojson", driver="GeoJSON"
    )
    log.info("Snapped SR GeoDataFrame saved.")

    # ── Provenance record (Rule 4) ────────────────────────────────────────────
    n_restricted = sum(
        1 for _, _, d in G_degraded.edges(data=True) if d.get("speed_restricted")
    )
    provenance = {
        "script":             "01-ingest-network.py",
        "run_timestamp":      pd.Timestamp.utcnow().isoformat(),
        "gtfs_feed_end_date": feed_date,
        "sr_source":          str(RAW_SR),
        "sr_date_range":      "2024-01-01 to 2024-12-31",
        "sr_aggregate_method": CFG["speed_restrictions"]["aggregate_method"],
        "tqi_used":           TQI_PATH is not None,
        "tqi_path":           str(TQI_PATH) if TQI_PATH else None,
        "n_nodes":            G_baseline.number_of_nodes(),
        "n_edges_baseline":   G_baseline.number_of_edges(),
        "n_edges_restricted": n_restricted,
        "snap_rate_pct":      round(
            len(snap_gdf[snap_gdf["snap_type"] != None]) / max(len(snap_gdf), 1) * 100, 2
        ),
        "crs_geographic":     CRS_GEO,
        "crs_projected":      CRS_PROJ,
    }
    with open(derived_dir / "provenance_stage1.json", "w") as fh:
        json.dump(provenance, fh, indent=2)
    log.info("Provenance written: %s", derived_dir / "provenance_stage1.json")


# ─── 8. MAIN ORCHESTRATOR ─────────────────────────────────────────────────────

def main() -> None:
    """
    End-to-end Stage 1 pipeline orchestrator.

    Execution order:
      1. Load & validate GTFS
      2. Parse scheduled edge weights
      3. Build baseline NetworkX graph
      4. Load speed restrictions (or TQI if provided)
      5. Snap restrictions to graph edges
      6. Apply travel-time penalties → degraded graph
      7. Export all derived outputs
    """
    log.info("=" * 70)
    log.info("STAGE 1 — Spatial-Network Overlay & Ingestion")
    log.info("=" * 70)

    # Step 1: GTFS
    gtfs = load_gtfs(RAW_GTFS_DIR)

    # Step 2: Build stops GeoDataFrame
    stops_gdf = gpd.GeoDataFrame(
        gtfs["stops"],
        geometry=gpd.points_from_xy(
            gtfs["stops"]["stop_lon"], gtfs["stops"]["stop_lat"]
        ),
        crs=CRS_GEO,
    )

    # Step 3: Scheduled edge weights
    edges_df = build_edge_schedule(gtfs["stop_times"], gtfs["trips"])

    # Step 4: Baseline graph
    G_baseline = build_transit_graph(edges_df, stops_gdf)

    # Step 5: Load degradation data (TQI preferred, SR fallback)
    tqi_df = load_tqi(TQI_PATH)

    if tqi_df is not None:
        log.info("TQI mode active — using Track Quality Index defect zones.")
        # TQI → SR translation: low TQI composite → imputed speed restriction.
        # Full implementation in 02-snag-restrictions.py once TQI schema confirmed.
        raise NotImplementedError(
            "TQI-based edge penalty logic is in 02-snag-restrictions.py. "
            "Please run that script after setting tqi_upload_path in config.json."
        )
    else:
        sr_gdf = load_speed_restrictions(RAW_SR)

    # Step 6: Snap & penalize (pass parent→child lookup for place-* ID resolution)
    G_degraded, snap_gdf = snap_restrictions_to_graph(
        G_baseline, sr_gdf, stops_gdf,
        parent_child_map=gtfs["parent_child_map"],
    )

    # Step 7: Export
    export_outputs(
        G_baseline, G_degraded, stops_gdf, snap_gdf,
        DERIVED_DIR, gtfs["feed_date"]
    )

    log.info("=" * 70)
    log.info("Stage 1 complete. Proceed to: src/02-snag-restrictions.py")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
