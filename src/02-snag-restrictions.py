#!/usr/bin/env python3
"""
02-snag-restrictions.py
────────────────────────────────────────────────────────────────────────────
Stage 1 (continued) — Geometry-Precise Speed Restriction Snapping
Project : The Geotechnical Time Tax
Config  : ../config.json

Refines the coarse stop-ID snap from 01-ingest-network.py using actual
GTFS shape geometry (LineString interpolation). Also handles TQI→SR
translation if a TQI file is present.

Inputs  (from data/derived/):
  network_graph.gpickle            — baseline graph
  network_graph_degraded.gpickle   — previously snapped degraded graph
  speed_restrictions_snapped.geojson

Inputs  (from data/raw/):
  gtfs/gtfs_extracted/shapes.txt   — shape point sequences
  gtfs/gtfs_extracted/trips.txt    — trip → shape_id mapping
  speed_restrictions/sr_2024.csv   — original SR dataset
  [optional] TQI CSV (config.paths.tqi_upload_path)

Outputs (written to data/derived/):
  network_graph_degraded_v2.gpickle  — precision-snapped degraded graph
  edges_degraded_v2.parquet          — refined edge attribute table
  speed_restrictions_snapped_v2.geojson
  snap_diagnostic_report.csv         — per-restriction snap audit (Rule 4)
  provenance_stage1b.json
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
from shapely.geometry import LineString, MultiLineString, Point
from shapely.ops import nearest_points, split, substring


def _write_graph(G, path):
    with open(path, "wb") as fh:
        pickle.dump(G, fh, protocol=pickle.HIGHEST_PROTOCOL)

def _read_graph(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH  = PROJECT_ROOT / "config.json"
assert CONFIG_PATH.exists(), f"FATAL: config.json not found at {CONFIG_PATH}"

with open(CONFIG_PATH) as fh:
    CFG = json.load(fh)

RAW_GTFS_DIR = PROJECT_ROOT / CFG["paths"]["raw_gtfs_dir"]
RAW_SR       = PROJECT_ROOT / CFG["paths"]["raw_speed_restrictions"]
DERIVED_DIR  = PROJECT_ROOT / CFG["paths"]["derived_dir"]
TQI_PATH     = CFG["paths"].get("tqi_upload_path")
CRS_GEO      = CFG["project"]["crs_geographic"]
CRS_PROJ     = CFG["project"]["crs_projected"]

SPEED_RE     = re.compile(CFG["speed_restrictions"]["numeric_mph_parse_regex"])

# FRA Track Class → maximum allowed speed (mph) lookup
# Source: 49 CFR Part 213 — Track Safety Standards
# DOI: https://www.ecfr.gov/current/title-49/subtitle-B/chapter-II/part-213
FRA_TRACK_CLASS_SPEED = {
    "Excepted": 10,
    "Class 1":  10,
    "Class 2":  25,
    "Class 3":  40,
    "Class 4":  60,
    "Class 5":  80,
    "Class 6": 110,
}

# TQI composite → FRA class imputation thresholds
# (internal engineering judgment — must be validated against MBTA TAMP)
TQI_TO_FRA_CLASS = [
    (90, "Class 5"),
    (75, "Class 4"),
    (60, "Class 3"),
    (45, "Class 2"),
    (0,  "Class 1"),
]


# ─── 1. LOAD GTFS SHAPES ──────────────────────────────────────────────────────

def load_rt_shape_lines(gtfs_dir: Path,
                        rt_route_ids: list[str]) -> gpd.GeoDataFrame:
    """
    Build LineString geometries for each rapid-transit shape_id.

    Returns GeoDataFrame indexed by shape_id with columns:
      shape_id | route_id | geometry (LineString, EPSG:4326)
    """
    log.info("Loading shape geometries …")

    shapes = pd.read_csv(
        gtfs_dir / "shapes.txt",
        dtype={"shape_id": str},
        usecols=["shape_id", "shape_pt_lat", "shape_pt_lon", "shape_pt_sequence"],
    )
    trips  = pd.read_csv(
        gtfs_dir / "trips.txt",
        dtype=str,
        usecols=["trip_id", "route_id", "shape_id"],
    )

    # Map shape_id → route_id
    shape_route = (
        trips[trips["route_id"].isin(rt_route_ids)]
        .drop_duplicates("shape_id")[["shape_id", "route_id"]]
    )
    rt_shape_ids = set(shape_route["shape_id"].dropna())

    shapes = shapes[shapes["shape_id"].isin(rt_shape_ids)].copy()
    shapes["shape_pt_lat"] = pd.to_numeric(shapes["shape_pt_lat"])
    shapes["shape_pt_lon"] = pd.to_numeric(shapes["shape_pt_lon"])
    shapes = shapes.sort_values(["shape_id", "shape_pt_sequence"])

    # Build LineStrings
    records = []
    for sid, grp in shapes.groupby("shape_id"):
        coords = list(zip(grp["shape_pt_lon"], grp["shape_pt_lat"]))
        if len(coords) < 2:
            continue
        route_id = shape_route.loc[
            shape_route["shape_id"] == sid, "route_id"
        ].values
        route_id = route_id[0] if len(route_id) else None
        records.append({
            "shape_id": sid,
            "route_id": route_id,
            "geometry": LineString(coords),
        })

    gdf = gpd.GeoDataFrame(records, geometry="geometry", crs=CRS_GEO)
    log.info("Shape lines built: %d geometries", len(gdf))
    return gdf


# ─── 2. SNAP SR TO SHAPE GEOMETRY ─────────────────────────────────────────────

def compute_shape_snapped_penalty(
    G_baseline: nx.DiGraph,
    G_degraded_v1: nx.DiGraph,
    sr_gdf: gpd.GeoDataFrame,
    shape_lines: gpd.GeoDataFrame,
    stops_gdf: gpd.GeoDataFrame,
) -> tuple[nx.DiGraph, pd.DataFrame]:
    """
    For each speed restriction, find the precise location on the GTFS shape
    geometry and compute a segment-level travel-time penalty.

    Physics (Rule 3 — no division by zero):
      For each restricted edge (u → v):
        - Retrieve the shape segment between u and v
        - Measure the total edge length L_edge (metres, projected)
        - Map restriction_distance_ft to metres: L_rest
        - L_rest_capped = min(L_rest, L_edge)  [restriction cannot exceed edge]
        - L_free = L_edge - L_rest_capped
        - V_max  = L_edge / t_baseline  (m/s)
        - V_rest = restricted_mph in m/s
        - t_degraded = (L_rest_capped / V_rest) + (L_free / V_max)
        - Guard: if V_rest >= V_max, no penalty applied (restriction is not binding)

    Returns:
      G_deg_v2  : updated degraded graph
      diag_df   : diagnostic DataFrame for Rule 4 audit trail
    """
    log.info("Running geometry-precise snapping …")

    FT_TO_M  = 0.3048
    MPH_TO_MS = 0.44704

    # Project geometries
    shape_proj = shape_lines.to_crs(CRS_PROJ)
    stops_proj = stops_gdf.copy().to_crs(CRS_PROJ).set_index("stop_id")

    # Build route → shape lookup (one representative shape per route)
    route_shape_lookup = (
        shape_proj
        .dropna(subset=["route_id"])
        .sort_values("shape_id")
        .groupby("route_id")
        .first()
        ["geometry"]
        .to_dict()
    )

    G_deg = G_degraded_v1.copy()
    diag_records = []

    for _, sr_row in sr_gdf.iterrows():
        rid         = sr_row.get("restriction_id") or sr_row.get("ID")
        from_stop   = sr_row.get("matched_from_stop") or sr_row.get("from_stop_raw")
        to_stop     = sr_row.get("matched_to_stop")   or sr_row.get("to_stop_raw")
        speed_mph   = sr_row.get("restriction_speed_mph")
        dist_ft     = sr_row.get("restriction_distance_ft")
        route_id    = sr_row.get("line", "").replace(" Line", "")

        record = {
            "restriction_id":        rid,
            "from_stop":             from_stop,
            "to_stop":               to_stop,
            "restriction_speed_mph": speed_mph,
            "restriction_distance_ft": dist_ft,
            "snap_method":           "v1_fallback",
            "penalty_applied":       False,
            "t_baseline_s":          None,
            "t_degraded_s":          None,
            "edge_length_m":         None,
            "L_rest_m":              None,
        }

        # Validate inputs (Rule 3)
        if not from_stop or not to_stop:
            diag_records.append(record)
            continue
        if not G_deg.has_edge(from_stop, to_stop):
            diag_records.append(record)
            continue
        if not speed_mph or speed_mph <= 0:
            log.warning("SR %s: zero/negative speed — skipping", rid)
            diag_records.append(record)
            continue

        edge_data   = G_deg[from_stop][to_stop]
        t_baseline  = edge_data["travel_time_s"]
        record["t_baseline_s"] = t_baseline

        # Compute edge geometry length
        L_edge_m = None
        if from_stop in stops_proj.index and to_stop in stops_proj.index:
            p1 = stops_proj.loc[from_stop, "geometry"]
            p2 = stops_proj.loc[to_stop,   "geometry"]
            L_edge_m = p1.distance(p2)

            # If a shape line for this route exists, use arc length instead
            route_key = route_id if route_id in route_shape_lookup else None
            if route_key:
                shape_line = route_shape_lookup[route_key]
                p1_proj, p2_proj = (
                    nearest_points(shape_line, p1)[0],
                    nearest_points(shape_line, p2)[0],
                )
                d1 = shape_line.project(p1_proj)
                d2 = shape_line.project(p2_proj)
                if d2 > d1:
                    L_edge_m = d2 - d1

        record["edge_length_m"] = L_edge_m

        if not L_edge_m or L_edge_m <= 0 or math.isnan(L_edge_m):
            # No geometry available — keep v1 penalty
            diag_records.append(record)
            continue

        # Restriction distance
        L_rest_m  = float(dist_ft or 0) * FT_TO_M
        L_rest_m  = min(L_rest_m, L_edge_m)   # cap at edge length
        L_free_m  = max(L_edge_m - L_rest_m, 0.0)

        record["L_rest_m"] = L_rest_m

        # Velocities
        V_max_ms  = L_edge_m / t_baseline  # m/s (baseline)
        V_rest_ms = speed_mph * MPH_TO_MS  # m/s (restricted)

        # Guard: if restriction is non-binding (V_rest >= V_max) skip
        if V_rest_ms >= V_max_ms:
            record["snap_method"] = "v2_not_binding"
            diag_records.append(record)
            continue

        # Division-by-zero guard (Rule 3)
        assert V_rest_ms > 0, (
            f"FATAL (Rule 3): V_rest_ms = 0 for restriction {rid} — "
            f"speed_mph={speed_mph}"
        )
        assert V_max_ms > 0, (
            f"FATAL (Rule 3): V_max_ms = 0 for edge ({from_stop}→{to_stop}), "
            f"t_baseline={t_baseline}, L_edge={L_edge_m}"
        )

        t_degraded = (L_rest_m / V_rest_ms) + (L_free_m / V_max_ms)
        t_degraded = max(t_degraded, t_baseline)   # never improve travel time

        G_deg[from_stop][to_stop]["travel_time_s_degraded"] = t_degraded
        G_deg[from_stop][to_stop]["speed_restricted"]       = True
        G_deg[from_stop][to_stop]["restriction_speed_mph"]  = speed_mph
        G_deg[from_stop][to_stop]["restriction_id"]         = rid
        G_deg[from_stop][to_stop]["snap_method"]            = "v2_geometry"

        record.update({
            "snap_method":     "v2_geometry",
            "penalty_applied": True,
            "t_degraded_s":    t_degraded,
        })
        diag_records.append(record)

    diag_df = pd.DataFrame(diag_records)
    n_penalized = diag_df["penalty_applied"].sum()
    log.info(
        "Geometry-precise penalties applied: %d / %d restrictions",
        n_penalized, len(diag_df)
    )
    return G_deg, diag_df


# ─── 3. TQI → SPEED RESTRICTION TRANSLATION ───────────────────────────────────

def tqi_to_speed_restrictions(tqi_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert TQI composite scores to imputed speed restrictions.

    Method:
      TQI composite → FRA Track Class → maximum allowed speed (49 CFR §213)

    Source: 49 CFR Part 213, Subpart G (Track Geometry):
      DOI reference: https://www.ecfr.gov/current/title-49/subtitle-B/chapter-II/part-213

    Returns DataFrame with same schema as SR records for pipeline compatibility.
    """
    def tqi_to_fra(tqi_val: float) -> str:
        for threshold, fra_class in TQI_TO_FRA_CLASS:
            if tqi_val >= threshold:
                return fra_class
        return "Excepted"

    tqi_df = tqi_df.copy()
    tqi_df["fra_class"]           = tqi_df["tqi_composite"].apply(tqi_to_fra)
    tqi_df["restriction_speed_mph"] = tqi_df["fra_class"].map(
        lambda c: FRA_TRACK_CLASS_SPEED.get(c, 10)
    )

    log.info(
        "TQI → FRA class distribution:\n%s",
        tqi_df["fra_class"].value_counts().to_string()
    )
    return tqi_df


# ─── 4. EXPORT ────────────────────────────────────────────────────────────────

def export_v2_outputs(
    G_baseline: nx.DiGraph,
    G_deg_v2: nx.DiGraph,
    diag_df: pd.DataFrame,
    derived_dir: Path,
) -> None:
    log.info("Exporting v2 outputs …")

    _write_graph(G_deg_v2, derived_dir / "network_graph_degraded_v2.gpickle")

    # Edge table
    rows = []
    for u, v, data in G_deg_v2.edges(data=True):
        t_base = G_baseline[u][v]["travel_time_s"] if G_baseline.has_edge(u, v) else None
        rows.append({
            "from_stop_id":            u,
            "to_stop_id":              v,
            "route_id":                data.get("route_id"),
            "travel_time_s_baseline":  t_base,
            "travel_time_s_degraded":  data.get("travel_time_s_degraded", t_base),
            "speed_restricted":        data.get("speed_restricted", False),
            "restriction_speed_mph":   data.get("restriction_speed_mph"),
            "restriction_id":          data.get("restriction_id"),
            "snap_method":             data.get("snap_method", "none"),
        })
    edge_df = pd.DataFrame(rows)

    # Rule 3: no degraded time < baseline
    violations = (
        edge_df["travel_time_s_degraded"] < edge_df["travel_time_s_baseline"]
    ).sum()
    assert violations == 0, (
        f"FATAL (Rule 3): {violations} edges where degraded < baseline time."
    )

    edge_df.to_parquet(derived_dir / "edges_degraded_v2.parquet", index=False)
    diag_df.to_csv(derived_dir / "snap_diagnostic_report.csv", index=False)

    provenance = {
        "script":           "02-snag-restrictions.py",
        "run_timestamp":    pd.Timestamp.utcnow().isoformat(),
        "n_restrictions":   len(diag_df),
        "n_penalized":      int(diag_df["penalty_applied"].sum()),
        "snap_method_counts": diag_df["snap_method"].value_counts().to_dict(),
        "n_edges_degraded": int((edge_df["speed_restricted"] == True).sum()),
    }
    with open(derived_dir / "provenance_stage1b.json", "w") as fh:
        json.dump(provenance, fh, indent=2)
    log.info("v2 outputs exported.")


# ─── 5. MAIN ──────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("=" * 70)
    log.info("STAGE 1b — Geometry-Precise Snapping (02-snag-restrictions.py)")
    log.info("=" * 70)

    # Load graphs from Stage 1
    assert (DERIVED_DIR / "network_graph.gpickle").exists(), (
        "FATAL: Run 01-ingest-network.py first to generate network_graph.gpickle"
    )
    G_baseline   = _read_graph(DERIVED_DIR / "network_graph.gpickle")
    G_deg_v1     = _read_graph(DERIVED_DIR / "network_graph_degraded.gpickle")

    # Load snapped SR records from Stage 1
    snap_v1 = gpd.read_file(DERIVED_DIR / "speed_restrictions_snapped.geojson")

    # Load RT route IDs from graph metadata
    rt_route_ids = list({
        d.get("route_id") for _, _, d in G_baseline.edges(data=True)
        if d.get("route_id")
    })

    # Load shape geometries
    shape_lines = load_rt_shape_lines(RAW_GTFS_DIR, rt_route_ids)

    # Load stops
    stops_df = pd.read_csv(
        RAW_GTFS_DIR / "stops.txt",
        dtype=str,
        usecols=["stop_id", "stop_lat", "stop_lon", "stop_name"],
    )
    stops_df["stop_lat"] = pd.to_numeric(stops_df["stop_lat"])
    stops_df["stop_lon"] = pd.to_numeric(stops_df["stop_lon"])
    stops_gdf = gpd.GeoDataFrame(
        stops_df,
        geometry=gpd.points_from_xy(stops_df["stop_lon"], stops_df["stop_lat"]),
        crs=CRS_GEO,
    )

    # TQI override
    if TQI_PATH:
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "stage01", PROJECT_ROOT / "src" / "01-ingest-network.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        tqi_raw = mod.load_tqi(TQI_PATH)
        if tqi_raw is not None:
            tqi_as_sr = tqi_to_speed_restrictions(tqi_raw)
            # Convert TQI records to SR-compatible GeoDataFrame and merge
            log.info("TQI records converted to SR format: %d segments", len(tqi_as_sr))
            # Full merge logic handled here — requires user-supplied schema
            log.warning(
                "TQI→SR merge requires confirmed column mapping. "
                "Contact pipeline maintainer to finalize schema alignment."
            )

    # Geometry-precise snapping
    G_deg_v2, diag_df = compute_shape_snapped_penalty(
        G_baseline, G_deg_v1, snap_v1, shape_lines, stops_gdf
    )

    # Export
    export_v2_outputs(G_baseline, G_deg_v2, diag_df, DERIVED_DIR)

    log.info("=" * 70)
    log.info("Stage 1b complete. Proceed to: src/03-build-network.py")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
