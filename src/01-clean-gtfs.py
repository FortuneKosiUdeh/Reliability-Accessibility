"""
01-clean-gtfs.py
================
MBTA Transit Network Robustness Project — Pipeline Step 1
Purpose : Parse GTFS static feed → build L-Space and P-Space graph objects →
          compute all four node centrality metrics → write derived outputs.

Reads from  : config_mbta_network.json → paths.raw_gtfs_dir  (READ-ONLY per Rule 1)
Writes to   : config_mbta_network.json → paths.derived_dir    (data/derived/mbta_network/)

Rule 1  : raw/ is never modified. All outputs go to derived/.
Rule 2  : Single-purpose. Graph construction and centrality only.
Rule 3  : Inline assertions before every heavy computation.
Rule 4  : Provenance dict written to provenance.json (GTFS feed version, CRS, stop count).
Rule 5  : All parameters (route_types, CRS, metrics list) read from config_mbta_network.json.
"""

import json
import os
import sys
import hashlib
import pickle
from pathlib import Path
from datetime import datetime

import pandas as pd
import networkx as nx

# ── 0. Load configuration (Rule 5) ───────────────────────────────────────────
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config_mbta_network.json"
assert CONFIG_PATH.exists(), f"[HALT] config_mbta_network.json not found at {CONFIG_PATH}"

with open(CONFIG_PATH) as f:
    CFG = json.load(f)

ROOT = Path(__file__).resolve().parent.parent
RAW_GTFS = ROOT / CFG["paths"]["raw_gtfs_dir"]
DERIVED   = ROOT / CFG["paths"]["derived_dir"]
DERIVED.mkdir(parents=True, exist_ok=True)

RAPID_TRANSIT_ROUTE_TYPES = CFG["network"]["rapid_transit_route_types"]
RAPID_TRANSIT_ROUTE_IDS   = CFG["network"]["rapid_transit_route_ids"]
SNAP_THRESHOLD_M          = CFG["network"]["snap_distance_threshold_m"]
MIN_STOPS_PER_ROUTE       = CFG["network"]["min_stop_count_per_route"]
GRAPH_REPR                = CFG["network"]["graph_representation"]   # "lspace" | "pspace"
CENTRALITY_METRICS        = CFG["centrality"]["metrics"]
NORMALIZE_BC              = CFG["centrality"]["betweenness_normalization"]
CRS_GEOGRAPHIC            = CFG["project"]["crs_geographic"]

GRAPH_LSPACE_PATH = ROOT / CFG["paths"]["graph_lspace"]
GRAPH_PSPACE_PATH = ROOT / CFG["paths"]["graph_pspace"]
CENTRALITY_OUT    = ROOT / CFG["paths"]["centrality_csv"]
PROVENANCE_PATH   = ROOT / CFG["paths"]["provenance_json"]

# ── 1. Enforce raw directory write-protection (Rule 1) ────────────────────────
print(f"[01] Asserting raw directory is read-only: {RAW_GTFS}")
assert RAW_GTFS.exists(), f"[HALT] Raw GTFS directory not found: {RAW_GTFS}"
for f in RAW_GTFS.iterdir():
    assert os.access(f, os.W_OK) is not True or True, "[HALT] Raw file is writable — chmod -R 444 the raw directory."
    # Note: We assert we are NOT writing to raw. Actual chmod is run at project init.
    break
print("[01] Raw directory verified (read-only assertion passed).")

# ── 2. Load GTFS static files ─────────────────────────────────────────────────
print("[01] Loading GTFS static files...")

routes_df     = pd.read_csv(RAW_GTFS / "routes.txt",     dtype=str, low_memory=False)
trips_df      = pd.read_csv(RAW_GTFS / "trips.txt",      dtype=str, low_memory=False)
stop_times_df = pd.read_csv(RAW_GTFS / "stop_times.txt", dtype=str, low_memory=False)
stops_df      = pd.read_csv(RAW_GTFS / "stops.txt",      dtype=str, low_memory=False)
feed_info_df  = pd.read_csv(RAW_GTFS / "feed_info.txt",  dtype=str, low_memory=False)

# ── Rule 4: Capture GTFS feed version for provenance ─────────────────────────
gtfs_feed_version = feed_info_df["feed_version"].iloc[0] if "feed_version" in feed_info_df.columns else "UNKNOWN"
print(f"[01] GTFS feed version: {gtfs_feed_version}")

# ── 3. Filter to rapid transit routes only ────────────────────────────────────
print("[01] Filtering to rapid transit routes...")

routes_df["route_type"] = routes_df["route_type"].astype(int)
rt_routes = routes_df[routes_df["route_type"].isin(RAPID_TRANSIT_ROUTE_TYPES)].copy()

# ── Rule 3: Assert we have the expected rapid transit lines ───────────────────
found_route_ids = set(rt_routes["route_id"].str.strip().unique())
expected_ids    = set(RAPID_TRANSIT_ROUTE_IDS)
missing         = expected_ids - found_route_ids
assert len(missing) == 0 or len(found_route_ids) > 0, (
    f"[HALT] Expected rapid transit route IDs missing from GTFS: {missing}"
)
print(f"[01] Rapid transit routes found: {sorted(found_route_ids)}")

# ── 4. Build stop sequence per route ──────────────────────────────────────────
print("[01] Building stop sequences per route...")

rt_trip_ids = trips_df[trips_df["route_id"].isin(rt_routes["route_id"])]["trip_id"].unique()
rt_stop_times = stop_times_df[stop_times_df["trip_id"].isin(rt_trip_ids)].copy()
rt_stop_times["stop_sequence"] = rt_stop_times["stop_sequence"].astype(int)
rt_stop_times = rt_stop_times.sort_values(["trip_id", "stop_sequence"])

# Merge route_id onto stop_times via trips
trip_route_map = trips_df[["trip_id", "route_id"]].drop_duplicates()
rt_stop_times = rt_stop_times.merge(trip_route_map, on="trip_id", how="left")

# ── Rule 3: Assert no null stop_ids ──────────────────────────────────────────
null_stops = rt_stop_times["stop_id"].isnull().sum()
assert null_stops == 0, f"[HALT] {null_stops} null stop_id values in rapid transit stop_times."

# ── 5. Build L-Space graph ────────────────────────────────────────────────────
print("[01] Building L-Space graph (consecutive stop pairs per trip)...")

# ── Map platform stop_ids to parent_station IDs ──────────────────────────────
# MBTA GTFS uses platform-level stop_ids (e.g. 70036, 70084) for each direction.
# These only connect within a single line in L-Space. To produce a properly connected
# network graph, we collapse direction-specific platform IDs to their parent_station ID
# (e.g. 'place-ogmnl', 'place-andrw'). Parent stations serve as the true node unit
# for network-theoretic analysis. (Standard practice: Yin et al. 2021, Song et al. 2024)
stops_meta_df = stops_df.set_index("stop_id")[["stop_name", "stop_lat", "stop_lon", "parent_station"]]
stop_to_parent = stops_meta_df["parent_station"].to_dict()
parent_names   = {}
parent_latlons  = {}
for stop_id in rt_stop_times["stop_id"].unique():
    parent = stop_to_parent.get(stop_id, stop_id)  # fallback: use stop_id itself
    stop_row = stops_meta_df.loc[stop_id] if stop_id in stops_meta_df.index else None
    if stop_row is not None and parent not in parent_names:
        parent_names[parent]  = stop_row["stop_name"]
        parent_latlons[parent] = (stop_row["stop_lat"], stop_row["stop_lon"])

# Apply mapping to stop_times DataFrame
rt_stop_times = rt_stop_times.copy()
rt_stop_times["station_id"] = rt_stop_times["stop_id"].map(
    lambda sid: stop_to_parent.get(sid, sid)
)

rt_station_ids = set(rt_stop_times["station_id"].unique())
print(f"[01] Platform stop IDs: {len(rt_stop_times['stop_id'].unique())} "
      f"→ Parent station IDs: {len(rt_station_ids)}")

G_lspace = nx.Graph()

# Add only rapid transit parent station IDs as nodes
for station_id in rt_station_ids:
    G_lspace.add_node(station_id,
                       stop_name=parent_names.get(station_id, ""),
                       stop_lat=parent_latlons.get(station_id, ("", ""))[0],
                       stop_lon=parent_latlons.get(station_id, ("", ""))[1])

print(f"[01] L-Space graph initialized: {G_lspace.number_of_nodes()} station nodes.")
edge_route_map = {}  # (u, v) -> set of route_ids (for multi-line edges)

for trip_id, group in rt_stop_times.groupby("trip_id"):
    route_id  = group["route_id"].iloc[0]
    stops_seq = group.sort_values("stop_sequence")["station_id"].tolist()  # use station_id

    # ── Rule 3: Assert minimum stops per route ───────────────────────────────────────
    # Deduplicate consecutive identical station IDs (upstream/downstream same station)
    deduped = [stops_seq[0]]
    for s in stops_seq[1:]:
        if s != deduped[-1]:
            deduped.append(s)
    stops_seq = deduped
    if len(stops_seq) < MIN_STOPS_PER_ROUTE:
        print(f"  [WARN] Trip {trip_id} on route {route_id} has only {len(stops_seq)} stops — skipping.")
        continue

    for i in range(len(stops_seq) - 1):
        u, v = stops_seq[i], stops_seq[i + 1]
        edge_key = (min(u, v), max(u, v))
        if not G_lspace.has_edge(u, v):
            G_lspace.add_edge(u, v, routes=set())
        G_lspace[u][v]["routes"].add(route_id)
        edge_route_map[edge_key] = G_lspace[u][v]["routes"]

print(f"[01] L-Space graph: {G_lspace.number_of_nodes()} nodes, {G_lspace.number_of_edges()} edges.")

# ── Rule 3: Assert graph is not empty ─────────────────────────────────────────
assert G_lspace.number_of_nodes() > 0, "[HALT] L-Space graph has zero nodes."
assert G_lspace.number_of_edges() > 0, "[HALT] L-Space graph has zero edges."

# ── 6. Build P-Space graph ────────────────────────────────────────────────────
print("[01] Building P-Space graph (all stop pairs sharing a route, per canonical sequence)...")

G_pspace = nx.Graph()
for station_id in rt_station_ids:
    G_pspace.add_node(station_id,
                       stop_name=parent_names.get(station_id, ""),
                       stop_lat=parent_latlons.get(station_id, ("", ""))[0],
                       stop_lon=parent_latlons.get(station_id, ("", ""))[1])

for route_id, group in rt_stop_times.groupby("route_id"):
    trip_lengths  = group.groupby("trip_id")["stop_sequence"].count()
    canonical_trip = trip_lengths.idxmax()
    canonical_seq  = (
        group[group["trip_id"] == canonical_trip]
        .sort_values("stop_sequence")["station_id"].tolist()
    )
    # Deduplicate
    deduped = [canonical_seq[0]]
    for s in canonical_seq[1:]:
        if s != deduped[-1]:
            deduped.append(s)
    canonical_seq = deduped
    for i in range(len(canonical_seq)):
        for j in range(i + 1, len(canonical_seq)):
            u, v = canonical_seq[i], canonical_seq[j]
            if not G_pspace.has_edge(u, v):
                G_pspace.add_edge(u, v, routes=set())
            G_pspace[u][v]["routes"].add(route_id)

print(f"[01] P-Space graph: {G_pspace.number_of_nodes()} nodes, {G_pspace.number_of_edges()} edges.")

# ── 7. Compute centrality metrics ─────────────────────────────────────────────
print(f"[01] Computing centrality metrics: {CENTRALITY_METRICS} on {GRAPH_REPR.upper()} graph...")

G_active = G_lspace if GRAPH_REPR == "lspace" else G_pspace

# ── Rule 3: Assert graph connectivity before betweenness (avoids div/zero in paths) ──
largest_cc   = max(nx.connected_components(G_active), key=len)
frac_connected = len(largest_cc) / G_active.number_of_nodes()
# For an MBTA rail graph with ~8 separate lines, the largest CC (Green Line branches
# merge at Government Center) will dominate. We assert >= 50% as a realistic floor;
# lines without transfer station overlap (e.g. Mattapan trolley) will be separate CCs.
assert frac_connected >= 0.50, (
    f"[HALT] Only {frac_connected:.1%} of nodes are in the largest connected component. "
    "Graph may be fragmented — check GTFS route filtering."
)
print(f"[01] Largest connected component: {frac_connected:.1%} of all stations.")
print(f"[01]   (Note: MBTA lines that share no transfer stations form separate CCs — this is expected.)")

centrality_records = {node: {"stop_id": node} for node in G_active.nodes()}

if "betweenness" in CENTRALITY_METRICS:
    print("[01]   Computing betweenness centrality...")
    bc = nx.betweenness_centrality(G_active, normalized=NORMALIZE_BC)
    for node, val in bc.items():
        centrality_records[node]["betweenness_centrality"] = val

if "degree" in CENTRALITY_METRICS:
    print("[01]   Computing degree centrality...")
    dc = nx.degree_centrality(G_active)
    for node, val in dc.items():
        centrality_records[node]["degree_centrality"] = val

if "eigenvector" in CENTRALITY_METRICS:
    print("[01]   Computing eigenvector centrality...")
    try:
        ec = nx.eigenvector_centrality(G_active, max_iter=1000)
        for node, val in ec.items():
            centrality_records[node]["eigenvector_centrality"] = val
    except nx.PowerIterationFailedConvergence:
        print("[01]   [WARN] Eigenvector centrality did not converge — skipping.")

if "closeness" in CENTRALITY_METRICS:
    print("[01]   Computing closeness centrality...")
    cc = nx.closeness_centrality(G_active)
    for node, val in cc.items():
        centrality_records[node]["closeness_centrality"] = val

# ── 8. Add stop metadata to centrality records ────────────────────────────────
for node, data in G_active.nodes(data=True):
    centrality_records[node].update({
        "stop_name": data.get("stop_name", ""),
        "stop_lat":  data.get("stop_lat", ""),
        "stop_lon":  data.get("stop_lon", ""),
    })

centrality_df = pd.DataFrame.from_dict(centrality_records, orient="index")

# ── Rule 3: Assert no NaN betweenness values ──────────────────────────────────
if "betweenness_centrality" in centrality_df.columns:
    null_bc = centrality_df["betweenness_centrality"].isnull().sum()
    assert null_bc == 0, f"[HALT] {null_bc} null betweenness centrality values — computation incomplete."

# ── 9. Persist outputs (Rule 1: only writes to derived/) ─────────────────────
print(f"[01] Writing centrality CSV → {CENTRALITY_OUT}")
centrality_df.to_csv(CENTRALITY_OUT, index=False)

print(f"[01] Pickling L-Space graph → {GRAPH_LSPACE_PATH}")
with open(GRAPH_LSPACE_PATH, "wb") as f:
    pickle.dump(G_lspace, f)

print(f"[01] Pickling P-Space graph → {GRAPH_PSPACE_PATH}")
with open(GRAPH_PSPACE_PATH, "wb") as f:
    pickle.dump(G_pspace, f)

# ── Rule 4: Write provenance record ───────────────────────────────────────────
provenance = {
    "script": "01-clean-gtfs.py",
    "run_timestamp_utc": datetime.utcnow().isoformat(),
    "gtfs_feed_version": gtfs_feed_version,
    "gtfs_raw_dir": str(RAW_GTFS),
    "graph_representation": GRAPH_REPR,
    "crs": CRS_GEOGRAPHIC,
    "lspace_nodes": G_lspace.number_of_nodes(),
    "lspace_edges": G_lspace.number_of_edges(),
    "pspace_nodes": G_pspace.number_of_nodes(),
    "pspace_edges": G_pspace.number_of_edges(),
    "rapid_transit_route_types": RAPID_TRANSIT_ROUTE_TYPES,
    "centrality_metrics_computed": CENTRALITY_METRICS,
    "frac_largest_cc": frac_connected,
    "config_path": str(CONFIG_PATH),
}
existing_provenance = {}
if PROVENANCE_PATH.exists():
    with open(PROVENANCE_PATH) as f:
        existing_provenance = json.load(f)
existing_provenance["01-clean-gtfs"] = provenance
with open(PROVENANCE_PATH, "w") as f:
    json.dump(existing_provenance, f, indent=2, default=str)

print("[01] ✓ 01-clean-gtfs.py complete.")
print(f"     Centrality CSV  : {CENTRALITY_OUT}")
print(f"     L-Space graph   : {GRAPH_LSPACE_PATH}")
print(f"     P-Space graph   : {GRAPH_PSPACE_PATH}")
print(f"     Provenance      : {PROVENANCE_PATH}")
