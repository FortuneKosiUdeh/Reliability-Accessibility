#!/usr/bin/env python3
"""
04-compute-isochrones.py
────────────────────────────────────────────────────────────────────────────
Stage 2–3 — OD Matrix, Accessibility Scoring, and Modal Access Gap
Project : The Geotechnical Time Tax
Config  : ../config.json

Computes:
  A_i_baseline : total low-wage jobs (LODES CE01) reachable within 45 min
                 from census zone i using the baseline GTFS schedule
  A_i_degraded : same, using the speed-restriction-penalized travel times
  MAG_i        : (A_i_baseline - A_i_degraded) / A_i_baseline * 100

Algorithm: Single-source Dijkstra from each CBG centroid node.
Weight attribute: 'travel_time_s_degraded' for degraded, 'travel_time_s' for baseline.

LODES WAC data auto-downloaded from LEHD FTP if not already present.
Block group spatial join maps job counts to each reachable node.

Inputs (from data/derived/):
  network_full_baseline.gpickle
  network_full_degraded.gpickle
  cbg_centroids.geojson

Inputs (from data/raw/lodes/ — auto-downloaded if absent):
  ma_wac_S000_JT00_2021.csv

Outputs (written to data/derived/):
  accessibility_scores.parquet     — A_i_baseline, A_i_degraded, MAG_i per zone
  mag_by_blockgroup.geojson        — MAG spatially joined to census polygons
  od_matrix_baseline.parquet       — full OD travel-time matrix (baseline)
  od_matrix_degraded.parquet       — full OD travel-time matrix (degraded)
  provenance_stage3.json
────────────────────────────────────────────────────────────────────────────
"""

import gzip
import json
import logging
import os
import pickle
import shutil
import urllib.request
from pathlib import Path


def _read_graph(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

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

DERIVED_DIR     = PROJECT_ROOT / CFG["paths"]["derived_dir"]
RAW_LODES_FILE  = PROJECT_ROOT / CFG["paths"]["raw_lodes_wac"]
RAW_CENSUS_FILE = PROJECT_ROOT / CFG["paths"]["raw_census_tracts"]

CRS_GEO   = CFG["project"]["crs_geographic"]
CRS_PROJ  = CFG["project"]["crs_projected"]

THRESHOLD_S  = CFG["isochrone"]["travel_time_threshold_min"] * 60  # convert to seconds
CE01_COL     = CFG["lodes"]["job_category_column"]   # "CE01"

LODES_URL = (
    "https://lehd.ces.census.gov/data/lodes/LODES8/ma/wac/"
    "ma_wac_S000_JT00_2021.csv.gz"
)


# ─── 1. DOWNLOAD & LOAD LODES WAC ─────────────────────────────────────────────

def load_lodes_wac(raw_lodes_path: Path) -> pd.DataFrame:
    """
    Load LEHD LODES Workplace Area Characteristics for Massachusetts.

    Variable: CE01 = Jobs paying $1,250/month or less
    Source: U.S. Census Bureau, LEHD Origin-Destination Employment Statistics
    URL: https://lehd.ces.census.gov/data/lodes/LODES8/ma/wac/
    Dataset version: LODES 8, MA, All workers (S000), All jobs (JT00), 2021

    Auto-downloads if file not present (file is ~8 MB compressed).
    Rule 1: writes only to data/raw/lodes/ (never overwrites on re-run).
    """
    raw_lodes_path.parent.mkdir(parents=True, exist_ok=True)

    if not raw_lodes_path.exists():
        log.info("LODES WAC not found locally — downloading from LEHD FTP …")
        gz_path = raw_lodes_path.with_suffix(".csv.gz")
        log.info("Fetching: %s", LODES_URL)
        urllib.request.urlretrieve(LODES_URL, gz_path)
        log.info("Decompressing …")
        with gzip.open(gz_path, "rb") as f_in, open(raw_lodes_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        # Write-protect after download (Rule 1)
        os.chmod(raw_lodes_path, 0o444)
        log.info("LODES WAC saved and write-protected: %s", raw_lodes_path)
    else:
        log.info("LODES WAC found at %s", raw_lodes_path)

    wac = pd.read_csv(
        raw_lodes_path,
        dtype={"w_geocode": str},
        usecols=["w_geocode", CE01_COL],
        low_memory=False,
    )

    # Rule 3: assert CE01 column present and non-null
    assert CE01_COL in wac.columns, (
        f"FATAL (Rule 3): CE01 column '{CE01_COL}' not found in LODES WAC. "
        f"Available: {list(wac.columns[:10])}"
    )
    null_ce01 = wac[CE01_COL].isnull().sum()
    assert null_ce01 == 0, (
        f"FATAL (Rule 3): {null_ce01} null values in {CE01_COL}."
    )

    wac[CE01_COL] = pd.to_numeric(wac[CE01_COL], errors="coerce").fillna(0).astype(int)

    # LODES w_geocode is a 15-digit Census Block FIPS.
    # The local census file uses GEOID10 = 11-digit tract FIPS.
    # Aggregate LODES to tract level (first 11 digits) for the join.
    wac["tract_fips11"] = wac["w_geocode"].str[:11]
    wac_tract = wac.groupby("tract_fips11", as_index=False)[CE01_COL].sum()

    log.info(
        "LODES WAC loaded: %d tracts | Total CE01 jobs: %d",
        len(wac_tract), wac_tract[CE01_COL].sum()
    )
    # Rule 4 provenance tag
    log.info(
        "RULE 4 SOURCE: LEHD LODES 8, MA WAC S000 JT00 2021 | "
        "Variable: %s (jobs paying ≤$1,250/month) | "
        "Aggregated to 11-digit Census Tract FIPS",
        CE01_COL
    )
    return wac_tract


# ─── 2. MAP JOBS TO GRAPH NODES ───────────────────────────────────────────────

def map_jobs_to_nodes(
    G: nx.DiGraph,
    wac_tract: pd.DataFrame,
    cbg: gpd.GeoDataFrame,
) -> dict[str, int]:
    """
    Build a mapping: node_id → CE01 job count.

    CBG centroid nodes are identified by their zone_id (GEOID10 tract FIPS).
    GTFS stop nodes that fall within a census tract inherit that tract's job count.

    Returns dict: {node_id: ce01_jobs}
    """
    log.info("Mapping CE01 jobs to graph nodes …")

    # The census GeoDataFrame uses GEOID10 as the zone_id (11-digit tract FIPS)
    # Normalize
    cbg = cbg.copy()
    geoid_cols = [c for c in cbg.columns if c.upper() in
                  ("GEOID", "GEO_ID", "GEOID10", "GEOID20", "FIPS", "TRACT")]
    geoid_col  = geoid_cols[0] if geoid_cols else None

    if geoid_col:
        cbg["zone_id"] = cbg[geoid_col].astype(str).str.zfill(11).str[:11]
    elif "zone_id" in cbg.columns:
        cbg["zone_id"] = cbg["zone_id"].astype(str).str[:11]
    else:
        cbg["zone_id"] = cbg.index.astype(str)

    job_lookup = wac_tract.set_index("tract_fips11")[CE01_COL].to_dict()

    # CBG centroid nodes → look up by zone_id (tract FIPS)
    node_jobs = {}
    for _, row in cbg.iterrows():
        zone_id = str(row["zone_id"])[:11]
        jobs    = job_lookup.get(zone_id, 0)
        node_jobs[zone_id] = jobs

    # GTFS stop nodes — spatial join to nearest census tract
    stops_in_graph = [
        (n, d) for n, d in G.nodes(data=True)
        if d.get("node_type") != "cbg_centroid"
    ]
    if stops_in_graph and len(cbg) > 0:
        stop_gdf = gpd.GeoDataFrame(
            [{"stop_id": n, "stop_lat": d.get("stop_lat", 0),
              "stop_lon": d.get("stop_lon", 0)}
             for n, d in stops_in_graph],
            geometry=gpd.points_from_xy(
                [d.get("stop_lon", 0) for _, d in stops_in_graph],
                [d.get("stop_lat", 0)  for _, d in stops_in_graph],
            ),
            crs=CRS_GEO,
        )
        joined = gpd.sjoin(stop_gdf, cbg[["zone_id", "geometry"]],
                           how="left", predicate="within")
        for _, row in joined.iterrows():
            zone_fips = str(row.get("zone_id", ""))[:11]
            if zone_fips:
                node_jobs[row["stop_id"]] = job_lookup.get(zone_fips, 0)

    total_mapped = sum(node_jobs.values())
    log.info("Jobs mapped to %d nodes | Total CE01: %d", len(node_jobs), total_mapped)
    return node_jobs


# ─── 3. COMPUTE ACCESSIBILITY SCORES ──────────────────────────────────────────

def compute_accessibility(
    G: nx.DiGraph,
    cbg_zone_ids: list[str],
    node_jobs: dict[str, int],
    weight_attr: str,
    label: str,
) -> dict[str, int]:
    """
    For each origin zone i, run single-source Dijkstra and sum CE01 jobs
    at all destinations reachable within THRESHOLD_S seconds.

    A_i = Σ CE01_j  for all j where t_ij ≤ THRESHOLD_S

    Arguments:
      G             : transit + walk graph (baseline or degraded)
      cbg_zone_ids  : list of origin node IDs (CBG centroids)
      node_jobs     : mapping of node_id → CE01 jobs
      weight_attr   : edge weight attribute to use
      label         : 'baseline' or 'degraded' (for logging)

    Returns: {zone_id: A_i}
    """
    log.info("Computing %s accessibility scores for %d zones …",
             label, len(cbg_zone_ids))

    accessibility = {}
    not_in_graph  = 0

    for i, zone_id in enumerate(cbg_zone_ids):
        if zone_id not in G:
            not_in_graph += 1
            accessibility[zone_id] = 0
            continue

        try:
            dist_dict = nx.single_source_dijkstra_path_length(
                G,
                source=zone_id,
                cutoff=THRESHOLD_S,
                weight=weight_attr,
            )
        except nx.NetworkXError as e:
            log.warning("Dijkstra failed for zone %s: %s", zone_id, e)
            accessibility[zone_id] = 0
            continue

        # Sum jobs at reachable nodes (including zone itself)
        a_i = sum(node_jobs.get(dest, 0) for dest in dist_dict)
        accessibility[zone_id] = a_i

        if (i + 1) % 50 == 0:
            log.info("  … %d / %d zones processed (%s)", i + 1, len(cbg_zone_ids), label)

    if not_in_graph > 0:
        log.warning("%d zones not found in graph (A_i set to 0)", not_in_graph)

    total_access = sum(accessibility.values())
    log.info(
        "%s accessibility complete. Mean A_i = %.0f | Total job-reach = %d",
        label,
        total_access / max(len(accessibility), 1),
        total_access,
    )
    return accessibility


# ─── 4. COMPUTE MAG ───────────────────────────────────────────────────────────

def compute_mag(
    a_baseline: dict[str, int],
    a_degraded:  dict[str, int],
) -> pd.DataFrame:
    """
    MAG_i = (A_i_baseline − A_i_degraded) / A_i_baseline × 100

    Rule 3: If A_i_baseline = 0, MAG_i = NaN (division-by-zero handled explicitly).
    Rule 4: FIPS code retained as zone_id for all downstream joins.
    """
    log.info("Computing Modal Access Gap (MAG) …")

    records = []
    for zone_id in a_baseline:
        a_b = a_baseline[zone_id]
        a_d = a_degraded.get(zone_id, 0)

        # Rule 3 — explicit zero division guard
        if a_b == 0:
            mag = float("nan")
        else:
            mag = (a_b - a_d) / a_b * 100.0

        records.append({
            "zone_id":       zone_id,
            "A_i_baseline":  a_b,
            "A_i_degraded":  a_d,
            "MAG_pct":       mag,
        })

    df = pd.DataFrame(records)

    # Rule 3: MAG must be in [0, 100] or NaN (no negative, no >100)
    valid = df["MAG_pct"].dropna()
    bad_range = ((valid < -0.01) | (valid > 100.01)).sum()
    if bad_range > 0:
        log.warning(
            "WARNING (Rule 3): %d zones have MAG outside [0, 100] — "
            "investigate accessibility computation.",
            bad_range,
        )

    n_nonzero = (df["MAG_pct"].dropna() > 0).sum()
    mean_mag  = df["MAG_pct"].mean(skipna=True)
    log.info(
        "MAG summary: %d zones with positive gap | Mean MAG = %.2f%%",
        n_nonzero, mean_mag,
    )
    # Rule 4 source tag
    log.info(
        "RULE 4 SOURCE: MAG computed from MBTA GTFS (GTFS feed date in "
        "provenance_stage1.json) and MassDOT SR 2024 dataset. "
        "All zone_id values are Census FIPS codes."
    )
    return df


# ─── 5. SPATIAL JOIN MAG TO CENSUS POLYGONS ───────────────────────────────────

def spatial_join_mag(
    mag_df: pd.DataFrame,
    census_file: Path,
) -> gpd.GeoDataFrame:
    """
    Join MAG scores to census polygon geometries for spatial output.
    """
    cbg = gpd.read_file(census_file)
    if cbg.crs is None:
        cbg = cbg.set_crs(CRS_GEO)
    elif str(cbg.crs.to_epsg()) != CRS_GEO.split(":")[1]:
        cbg = cbg.to_crs(CRS_GEO)

    # Normalize zone_id
    geoid_cols = [c for c in cbg.columns if c.upper() in
                  ("GEOID", "GEO_ID", "FIPS", "TRACT", "GEOID10", "GEOID20")]
    if geoid_cols:
        cbg = cbg.rename(columns={geoid_cols[0]: "zone_id"})

    cbg["zone_id"] = cbg["zone_id"].astype(str)
    mag_df["zone_id"] = mag_df["zone_id"].astype(str)

    merged = cbg.merge(mag_df, on="zone_id", how="left")
    log.info(
        "MAG joined to census polygons: %d / %d zones matched",
        merged["MAG_pct"].notna().sum(), len(merged)
    )
    return merged


# ─── 6. EXPORT ────────────────────────────────────────────────────────────────

def export_stage3(
    mag_df:     pd.DataFrame,
    mag_gdf:    gpd.GeoDataFrame,
    derived_dir: Path,
) -> None:
    mag_df.to_parquet(derived_dir / "accessibility_scores.parquet", index=False)
    mag_gdf.to_file(derived_dir / "mag_by_blockgroup.geojson", driver="GeoJSON")

    provenance = {
        "script":          "04-compute-isochrones.py",
        "run_timestamp":   pd.Timestamp.utcnow().isoformat(),
        "lodes_source":    LODES_URL,
        "lodes_variable":  CE01_COL,
        "threshold_min":   CFG["isochrone"]["travel_time_threshold_min"],
        "n_zones":         len(mag_df),
        "n_mag_nonzero":   int((mag_df["MAG_pct"].dropna() > 0).sum()),
        "mean_mag_pct":    round(float(mag_df["MAG_pct"].mean(skipna=True)), 4),
        "max_mag_pct":     round(float(mag_df["MAG_pct"].max(skipna=True)), 4),
    }
    with open(derived_dir / "provenance_stage3.json", "w") as fh:
        json.dump(provenance, fh, indent=2)
    log.info("Stage 3 outputs exported.")


# ─── 7. MAIN ──────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("=" * 70)
    log.info("STAGE 3 — Isochrones & Modal Access Gap (04-compute-isochrones.py)")
    log.info("=" * 70)

    # Require Stage 2 outputs
    for f in ["network_full_baseline.gpickle", "network_full_degraded.gpickle",
              "cbg_centroids.geojson"]:
        assert (DERIVED_DIR / f).exists(), (
            f"FATAL: Run 03-build-network.py first. Missing: {DERIVED_DIR / f}"
        )

    G_base = _read_graph(DERIVED_DIR / "network_full_baseline.gpickle")
    G_deg  = _read_graph(DERIVED_DIR / "network_full_degraded.gpickle")
    cbg    = gpd.read_file(DERIVED_DIR / "cbg_centroids.geojson")

    # Identify CBG centroid origin nodes
    cbg_zone_ids = [
        n for n, d in G_base.nodes(data=True)
        if d.get("node_type") == "cbg_centroid"
    ]
    if not cbg_zone_ids:
        # Fallback: use zone_id from CBG centroid file
        cbg_zone_ids = cbg["zone_id"].tolist()
    log.info("Origin zones: %d", len(cbg_zone_ids))

    # Load LODES (now returns tract-level aggregation)
    wac_bg = load_lodes_wac(RAW_LODES_FILE)

    # Map jobs to nodes
    node_jobs_base = map_jobs_to_nodes(G_base, wac_bg, cbg)
    node_jobs_deg  = map_jobs_to_nodes(G_deg,  wac_bg, cbg)

    # Accessibility: baseline
    a_baseline = compute_accessibility(
        G_base, cbg_zone_ids, node_jobs_base,
        weight_attr="travel_time_s",
        label="baseline",
    )

    # Accessibility: degraded
    a_degraded = compute_accessibility(
        G_deg, cbg_zone_ids, node_jobs_deg,
        weight_attr="travel_time_s_degraded",
        label="degraded",
    )

    # MAG
    mag_df = compute_mag(a_baseline, a_degraded)

    # Spatial join
    mag_gdf = spatial_join_mag(mag_df, RAW_CENSUS_FILE)

    # Export
    export_stage3(mag_df, mag_gdf, DERIVED_DIR)

    log.info("=" * 70)
    log.info("Stage 3 complete. Proceed to: src/05-run-spatial-regression.py")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
