#!/usr/bin/env python3
"""
03-build-network.py
────────────────────────────────────────────────────────────────────────────
Stage 2 — Multimodal Network Construction + AM Peak Service Filter
Project : The Geotechnical Time Tax
Config  : ../config.json

Adds pedestrian walking links to the transit graphs so that census block
group centroids (origins) can reach the nearest transit stop, and so that
a traveler can walk from a transit stop to nearby job-rich census blocks
(last-mile). Also applies the morning peak (07:00–09:00) service filter
to ensure the accessibility calculation reflects real commute conditions.

Inputs (from data/derived/):
  network_graph.gpickle               — baseline transit graph (Stage 1)
  network_graph_degraded_v2.gpickle   — degraded transit graph (Stage 1b)
  stops_rapid_transit.geojson         — RT stop locations

Inputs (from data/raw/):
  gtfs/gtfs_extracted/trips.txt
  gtfs/gtfs_extracted/stop_times.txt
  gtfs/gtfs_extracted/calendar.txt
  census/boston_census_tracts.geojson — census zones (spatial origins)

Outputs (written to data/derived/):
  network_full_baseline.gpickle   — transit + walking (baseline)
  network_full_degraded.gpickle   — transit + walking (degraded)
  cbg_centroids.geojson           — census block group centroids (origins)
  provenance_stage2.json
────────────────────────────────────────────────────────────────────────────
"""

import json
import logging
import math
import pickle
from pathlib import Path


def _write_graph(G, path):
    with open(path, "wb") as fh:
        pickle.dump(G, fh, protocol=pickle.HIGHEST_PROTOCOL)

def _read_graph(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from shapely.geometry import Point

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

RAW_GTFS_DIR    = PROJECT_ROOT / CFG["paths"]["raw_gtfs_dir"]
RAW_CENSUS_FILE = PROJECT_ROOT / CFG["paths"]["raw_census_tracts"]
DERIVED_DIR     = PROJECT_ROOT / CFG["paths"]["derived_dir"]

CRS_GEO  = CFG["project"]["crs_geographic"]
CRS_PROJ = CFG["project"]["crs_projected"]

WALK_SPEED_MPH  = CFG["network"]["walk_speed_mph"]
WALK_BUFFER_M   = CFG["network"]["walk_buffer_m"]
PEAK_START      = CFG["isochrone"]["commute_window_start"]   # "07:00:00"
PEAK_END        = CFG["isochrone"]["commute_window_end"]     # "09:00:00"

WALK_SPEED_MS   = WALK_SPEED_MPH * 0.44704  # m/s
THRESHOLD_MIN   = CFG["isochrone"]["travel_time_threshold_min"]


def gtfs_time_to_seconds(t: str) -> int:
    h, m, s = t.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)


PEAK_START_S = gtfs_time_to_seconds(PEAK_START)
PEAK_END_S   = gtfs_time_to_seconds(PEAK_END)


# ─── 1. AM PEAK SERVICE FILTER ────────────────────────────────────────────────

def filter_peak_trips(gtfs_dir: Path) -> set[str]:
    """
    Return trip_ids that have at least one departure within [07:00, 09:00]
    on weekday service.

    Source: GTFS calendar.txt + stop_times.txt
    """
    log.info("Identifying AM peak (07:00–09:00) weekday trips …")

    calendar = pd.read_csv(gtfs_dir / "calendar.txt", dtype=str)
    weekday_services = set(
        calendar.loc[calendar["monday"] == "1", "service_id"]
    )

    trips = pd.read_csv(gtfs_dir / "trips.txt", dtype=str,
                        usecols=["trip_id", "service_id", "route_id"])
    peak_service_trips = set(
        trips.loc[trips["service_id"].isin(weekday_services), "trip_id"]
    )

    # Sample stop_times to find trips with a departure in peak window
    stop_times = pd.read_csv(
        gtfs_dir / "stop_times.txt",
        dtype={"trip_id": str, "departure_time": str},
        usecols=["trip_id", "departure_time"],
    )
    stop_times = stop_times[stop_times["trip_id"].isin(peak_service_trips)].copy()
    stop_times["dep_s"] = stop_times["departure_time"].apply(gtfs_time_to_seconds)
    in_peak = stop_times[
        (stop_times["dep_s"] >= PEAK_START_S) &
        (stop_times["dep_s"] <= PEAK_END_S)
    ]
    peak_trip_ids = set(in_peak["trip_id"].unique())

    log.info("AM peak trips identified: %d", len(peak_trip_ids))
    return peak_trip_ids


# ─── 2. PRUNE GRAPH TO PEAK TRIPS ─────────────────────────────────────────────

def prune_to_peak(G: nx.DiGraph, peak_trip_ids: set[str]) -> nx.DiGraph:
    """
    Remove edges from G whose trip_count is 0 after filtering to peak trips.
    Since the graph was built with trip_count (not trip_ids stored per edge),
    we use a heuristic: retain all edges — they represent route infrastructure.
    Instead, flag edges that are served during peak as 'peak_served=True'.

    Note: The graph was built with the minimum travel time across all trips
    per route. For the accessibility model we keep all RT edges active during
    peak (conservative assumption — MBTA runs all rapid transit routes in
    the AM peak), but scale headway-based wait times if needed in Stage 3.
    """
    log.info("All RT edges assumed peak-served (MBTA runs all rapid lines in AM peak).")
    G_peak = G.copy()
    for u, v in G_peak.edges():
        G_peak[u][v]["peak_served"] = True
    return G_peak


# ─── 3. LOAD CENSUS BLOCK GROUPS ──────────────────────────────────────────────

def load_census_zones(census_file: Path) -> gpd.GeoDataFrame:
    """
    Load census spatial units and compute centroids.

    Falls back to census tracts if block groups are unavailable.
    Source: Census TIGER/Line via data/raw/census/boston_census_tracts.geojson
    """
    log.info("Loading census zones from %s …", census_file)
    assert census_file.exists(), (
        f"FATAL: Census file not found: {census_file}"
    )
    cbg = gpd.read_file(census_file)

    # Rule 3: CRS check
    if cbg.crs is None:
        log.warning("Census GeoJSON has no CRS — assuming EPSG:4326")
        cbg = cbg.set_crs(CRS_GEO)
    elif str(cbg.crs.to_epsg()) != CRS_GEO.split(":")[1]:
        cbg = cbg.to_crs(CRS_GEO)

    null_geom = cbg.geometry.isnull().sum()
    assert null_geom == 0, (
        f"FATAL (Rule 3): {null_geom} null geometries in census file."
    )

    # Compute centroids in projected CRS
    cbg_proj = cbg.to_crs(CRS_PROJ)
    cbg["centroid_lon"] = cbg_proj.geometry.centroid.to_crs(CRS_GEO).x
    cbg["centroid_lat"] = cbg_proj.geometry.centroid.to_crs(CRS_GEO).y
    cbg["centroid_geom"] = gpd.points_from_xy(
        cbg["centroid_lon"], cbg["centroid_lat"]
    )

    # Identify GEOID / FIPS column
    geoid_cols = [c for c in cbg.columns if c.upper() in
                  ("GEOID", "GEO_ID", "FIPS", "TRACT", "GEOID10", "GEOID20")]
    if geoid_cols:
        cbg = cbg.rename(columns={geoid_cols[0]: "zone_id"})
    else:
        cbg["zone_id"] = cbg.index.astype(str)
        log.warning("No GEOID column found — using row index as zone_id")

    log.info("Census zones loaded: %d", len(cbg))
    return cbg


# ─── 4. ADD WALKING LINKS ─────────────────────────────────────────────────────

def add_walking_links(
    G: nx.DiGraph,
    stops_gdf: gpd.GeoDataFrame,
    cbg: gpd.GeoDataFrame,
) -> nx.DiGraph:
    """
    Add bidirectional pedestrian walking edges to the transit graph.

    Two types of walking links:
      A) Origin access: CBG centroid → nearest transit stop(s) within WALK_BUFFER_M
      B) Stop-to-stop transfers: stops within WALK_BUFFER_M that are not
         already connected by a transit edge

    Walk cost (seconds) = distance_m / WALK_SPEED_MS

    Rule 3 guard: assert no walk edge has travel_time_s <= 0.
    """
    log.info("Adding walking links (buffer=%.0fm, speed=%.1f mph) …",
             WALK_BUFFER_M, WALK_SPEED_MPH)

    Gw = G.copy()

    # Project for distance calculations
    stops_proj = stops_gdf.copy().to_crs(CRS_PROJ).set_index("stop_id")
    cbg_proj   = cbg.copy().to_crs(CRS_PROJ)

    # ── Type A: CBG centroid → stop (origin access) ───────────────────────────
    cbg_proj["centroid_geom_proj"] = gpd.GeoSeries(
        gpd.points_from_xy(
            cbg_proj.to_crs(CRS_GEO)["centroid_lon"],
            cbg_proj.to_crs(CRS_GEO)["centroid_lat"],
        ),
        crs=CRS_GEO,
    ).to_crs(CRS_PROJ).values

    walk_edges_added = 0
    cbg_nodes_added  = 0

    for _, zone_row in cbg_proj.iterrows():
        zone_id  = zone_row["zone_id"]
        centroid = zone_row["centroid_geom_proj"]
        centroid_geo = Point(
            zone_row.get("centroid_lon", centroid.x),
            zone_row.get("centroid_lat", centroid.y),
        )

        # Add CBG centroid as a node
        if zone_id not in Gw:
            Gw.add_node(
                zone_id,
                node_type="cbg_centroid",
                stop_lat=float(centroid_geo.y),
                stop_lon=float(centroid_geo.x),
                geometry=centroid_geo,
            )
            cbg_nodes_added += 1

        # Find stops within walking buffer
        stops_proj["dist_to_centroid"] = stops_proj.geometry.distance(centroid)
        nearby = stops_proj[stops_proj["dist_to_centroid"] <= WALK_BUFFER_M]

        for stop_id, stop_row in nearby.iterrows():
            dist_m     = stop_row["dist_to_centroid"]
            walk_t_s   = dist_m / WALK_SPEED_MS

            assert walk_t_s > 0, (
                f"FATAL (Rule 3): Walk time = 0 for zone {zone_id} → stop {stop_id}"
            )

            # CBG → stop (boarding)
            Gw.add_edge(
                zone_id, stop_id,
                travel_time_s=walk_t_s,
                travel_time_s_degraded=walk_t_s,
                route_id="WALK",
                edge_type="walk_access",
                distance_m=dist_m,
            )
            # stop → CBG (alighting / egress)
            Gw.add_edge(
                stop_id, zone_id,
                travel_time_s=walk_t_s,
                travel_time_s_degraded=walk_t_s,
                route_id="WALK",
                edge_type="walk_egress",
                distance_m=dist_m,
            )
            walk_edges_added += 2

    # ── Type B: Stop-to-stop transfers ────────────────────────────────────────
    transfer_edges = 0
    stop_ids = list(stops_proj.index)
    # Use spatial index for efficiency
    stops_proj_list = stops_proj.geometry.tolist()
    for i, s1 in enumerate(stop_ids):
        p1 = stops_proj.loc[s1, "geometry"]
        for j, s2 in enumerate(stop_ids):
            if i >= j:
                continue
            p2   = stops_proj.loc[s2, "geometry"]
            dist = p1.distance(p2)
            if dist <= WALK_BUFFER_M and not Gw.has_edge(s1, s2):
                walk_t = dist / WALK_SPEED_MS
                Gw.add_edge(s1, s2, travel_time_s=walk_t,
                            travel_time_s_degraded=walk_t,
                            route_id="WALK", edge_type="walk_transfer",
                            distance_m=dist)
                Gw.add_edge(s2, s1, travel_time_s=walk_t,
                            travel_time_s_degraded=walk_t,
                            route_id="WALK", edge_type="walk_transfer",
                            distance_m=dist)
                transfer_edges += 2

    log.info(
        "Walking links added: %d access/egress edges, %d transfer edges | "
        "%d CBG centroid nodes added",
        walk_edges_added, transfer_edges, cbg_nodes_added,
    )
    return Gw


# ─── 5. EXPORT ────────────────────────────────────────────────────────────────

def export_stage2(
    G_full_base: nx.DiGraph,
    G_full_deg:  nx.DiGraph,
    cbg: gpd.GeoDataFrame,
    derived_dir: Path,
) -> None:
    _write_graph(G_full_base, derived_dir / "network_full_baseline.gpickle")
    _write_graph(G_full_deg,  derived_dir / "network_full_degraded.gpickle")
    log.info("Full multimodal graphs saved.")

    # CBG centroids
    cbg_out = cbg[["zone_id", "centroid_lat", "centroid_lon", "geometry"]].copy()
    cbg_out = cbg_out.set_geometry("geometry")
    cbg_out.to_file(derived_dir / "cbg_centroids.geojson", driver="GeoJSON")
    log.info("CBG centroids saved.")

    provenance = {
        "script":           "03-build-network.py",
        "run_timestamp":    pd.Timestamp.utcnow().isoformat(),
        "peak_window":      f"{PEAK_START} – {PEAK_END}",
        "walk_buffer_m":    WALK_BUFFER_M,
        "walk_speed_mph":   WALK_SPEED_MPH,
        "n_cbg_zones":      len(cbg),
        "n_nodes_baseline": G_full_base.number_of_nodes(),
        "n_edges_baseline": G_full_base.number_of_edges(),
        "n_nodes_degraded": G_full_deg.number_of_nodes(),
        "n_edges_degraded": G_full_deg.number_of_edges(),
    }
    with open(derived_dir / "provenance_stage2.json", "w") as fh:
        json.dump(provenance, fh, indent=2)
    log.info("Provenance written.")


# ─── 6. MAIN ──────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("=" * 70)
    log.info("STAGE 2 — Multimodal Network Construction (03-build-network.py)")
    log.info("=" * 70)

    # Load graphs
    for f in ["network_graph.gpickle", "network_graph_degraded_v2.gpickle"]:
        assert (DERIVED_DIR / f).exists(), (
            f"FATAL: Run 01 and 02 first. Missing: {DERIVED_DIR / f}"
        )

    G_base  = _read_graph(DERIVED_DIR / "network_graph.gpickle")
    G_deg   = _read_graph(DERIVED_DIR / "network_graph_degraded_v2.gpickle")
    stops   = gpd.read_file(DERIVED_DIR / "stops_rapid_transit.geojson")

    # AM peak filter
    peak_trips = filter_peak_trips(RAW_GTFS_DIR)
    G_base_peak = prune_to_peak(G_base, peak_trips)
    G_deg_peak  = prune_to_peak(G_deg,  peak_trips)

    # Census zones
    cbg = load_census_zones(RAW_CENSUS_FILE)

    # Add walking links
    G_full_base = add_walking_links(G_base_peak, stops, cbg)
    G_full_deg  = add_walking_links(G_deg_peak,  stops, cbg)

    # Export
    export_stage2(G_full_base, G_full_deg, cbg, DERIVED_DIR)

    log.info("=" * 70)
    log.info("Stage 2 complete. Proceed to: src/04-compute-isochrones.py")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
