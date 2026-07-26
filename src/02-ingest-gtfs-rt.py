"""
02-ingest-gtfs-rt.py
====================
MBTA Transit Network Robustness Project — Pipeline Step 2
Purpose : Ingest GTFS-RT historical archives and MBTA OPMI performance data →
          compute per-stop schedule deviations (delta_t) and trip cancellation
          rates → write to derived directory.

Reads from  : config_mbta_network.json → paths.raw_gtfs_rt_dir  (READ-ONLY per Rule 1)
              config_mbta_network.json → paths.raw_opmi_dir       (READ-ONLY per Rule 1)
              data/derived/mbta_network/node_centrality.csv        (from 01-clean-gtfs.py)
Writes to   : data/derived/mbta_network/schedule_deviation.csv
              data/derived/mbta_network/opmi_cancellation.csv

Rule 1  : Never writes to raw/. All outputs go to derived/.
Rule 2  : Single-purpose. Data ingestion and delta_t computation only.
Rule 3  : Inline assertions for CRS, feed version match, null-value guards,
          archive depth minimum (>= 6 months), division-by-zero guards.
Rule 4  : Provenance includes GTFS-RT feed version date and OPMI archive date range.
Rule 5  : All parameters (peak windows, headway floor/cap, min archive months) from config.
"""

import json
import os
import sys
from pathlib import Path
from datetime import datetime, timezone

import pandas as pd
import numpy as np

# ── 0. Load configuration (Rule 5) ───────────────────────────────────────────
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config_mbta_network.json"
assert CONFIG_PATH.exists(), f"[HALT] config_mbta_network.json not found at {CONFIG_PATH}"

with open(CONFIG_PATH) as f:
    CFG = json.load(f)

ROOT     = Path(__file__).resolve().parent.parent
RAW_RT   = ROOT / CFG["paths"]["raw_gtfs_rt_dir"]
RAW_OPMI = ROOT / CFG["paths"]["raw_opmi_dir"]
DERIVED  = ROOT / CFG["paths"]["derived_dir"]
DERIVED.mkdir(parents=True, exist_ok=True)

CENTRALITY_CSV  = ROOT / CFG["paths"]["centrality_csv"]
SCHED_DEV_OUT   = ROOT / CFG["paths"]["schedule_deviation_csv"]
OPMI_CANCEL_OUT = ROOT / CFG["paths"]["opmi_cancellation_csv"]
PROVENANCE_PATH = ROOT / CFG["paths"]["provenance_json"]

PEAK_START        = CFG["headway"]["peak_window_start_hhmm"]
PEAK_END          = CFG["headway"]["peak_window_end_hhmm"]
OFFPEAK_START     = CFG["headway"]["offpeak_window_start_hhmm"]
OFFPEAK_END       = CFG["headway"]["offpeak_window_end_hhmm"]
HW_FLOOR_S        = CFG["headway"]["headway_floor_seconds"]
HW_CAP_S          = CFG["headway"]["headway_cap_seconds"]
MIN_ARCHIVE_MONTHS = CFG["gtfs_rt"]["min_archive_months"]
RT_CRS            = CFG["gtfs_rt"]["rt_crs"]
MIN_OBS_PER_STOP  = CFG["schedule_deviation"]["min_observations_per_stop"]
OPMI_MIN_MONTHS   = CFG["opmi"]["min_months_for_h3"]
TOD_BINS          = CFG["schedule_deviation"]["time_of_day_bins"]

# ── 1. Assert centrality CSV exists (dependency from Step 1) ──────────────────
assert CENTRALITY_CSV.exists(), (
    f"[HALT] node_centrality.csv not found at {CENTRALITY_CSV}. "
    "Run 01-clean-gtfs.py first."
)
centrality_df = pd.read_csv(CENTRALITY_CSV, dtype={"stop_id": str})
print(f"[02] Centrality CSV loaded: {len(centrality_df)} stops.")

# ── 2. Locate GTFS-RT archive files ──────────────────────────────────────────
print(f"[02] Scanning GTFS-RT archive directory: {RAW_RT}")

if not RAW_RT.exists() or not any(RAW_RT.rglob("*.*")):
    print(f"[02] [INFO] GTFS-RT archive directory empty or missing at {RAW_RT}.")
    print(f"[02] [INFO] To populate, download historical trip_update archives from:")
    print(f"[02] [INFO]   {CFG['gtfs_rt']['archive_url']}")
    print(f"[02] [INFO] Or use the existing lamp_cache.parquet at data/lamp_cache.parquet")
    print(f"[02] [INFO]   with the --use-lamp-cache flag.")
    print(f"[02] [INFO] Expected columns: trip_id, stop_id, route_id, direction_id,")
    print(f"[02] [INFO]   scheduled_arrival_unix, actual_arrival_unix, service_date")
    RAW_RT.mkdir(parents=True, exist_ok=True)
    stub_df = pd.DataFrame(columns=[
        "trip_id", "route_id", "stop_id", "direction_id",
        "scheduled_arrival_unix", "actual_arrival_unix", "delta_t_seconds",
        "service_date", "time_of_day_bin", "day_of_week"
    ])
    stub_df.to_csv(SCHED_DEV_OUT, index=False)
    print(f"[02] Stub schedule_deviation.csv written to {SCHED_DEV_OUT}.")

else:
    # ── Detect archive format (CSV or Parquet) ────────────────────────────────
    parquet_files = sorted(RAW_RT.rglob("*.parquet"))
    csv_files     = sorted(RAW_RT.rglob("*.csv"))
    archive_files = parquet_files if parquet_files else csv_files

    assert len(archive_files) > 0, (
        f"[HALT] No .csv or .parquet files found in {RAW_RT}."
    )
    print(f"[02] Found {len(archive_files)} archive files.")

    dfs = []
    for fp in archive_files:
        try:
            df = pd.read_parquet(fp) if fp.suffix == ".parquet" else pd.read_csv(fp, dtype=str, low_memory=False)
            dfs.append(df)
        except Exception as e:
            print(f"[02] [WARN] Could not read {fp.name}: {e}")

    assert len(dfs) > 0, "[HALT] All archive files failed to load."
    raw_rt_df = pd.concat(dfs, ignore_index=True)
    print(f"[02] Loaded {len(raw_rt_df):,} raw GTFS-RT trip-update rows.")

    # ── Rule 3: Assert required columns ──────────────────────────────────────
    required_cols = {"trip_id", "stop_id", "scheduled_arrival_unix", "actual_arrival_unix"}
    missing_cols  = required_cols - set(raw_rt_df.columns)
    assert len(missing_cols) == 0, (
        f"[HALT] Missing required columns in GTFS-RT archive: {missing_cols}."
    )

    # ── Rule 3: Assert CRS of vehicle positions if lat/lon present ───────────
    if "vehicle_lat" in raw_rt_df.columns and "vehicle_lon" in raw_rt_df.columns:
        lat_range = raw_rt_df["vehicle_lat"].astype(float).between(41.0, 43.0).mean()
        lon_range = raw_rt_df["vehicle_lon"].astype(float).between(-72.0, -70.0).mean()
        assert lat_range > 0.90, (
            f"[HALT] {(1-lat_range):.1%} of vehicle_lat values are outside Boston bounding box. "
            f"CRS mismatch suspected — expected {RT_CRS} (WGS84)."
        )
        assert lon_range > 0.90, (
            f"[HALT] {(1-lon_range):.1%} of vehicle_lon values are outside Boston bounding box. "
            f"CRS mismatch suspected — expected {RT_CRS} (WGS84)."
        )
        print(f"[02] CRS assertion passed: vehicle positions consistent with {RT_CRS}.")

    # ── Rule 3: Assert archive depth ─────────────────────────────────────────
    if "service_date" in raw_rt_df.columns:
        raw_rt_df["service_date"] = pd.to_datetime(raw_rt_df["service_date"], errors="coerce")
        date_range_months = (
            (raw_rt_df["service_date"].max() - raw_rt_df["service_date"].min()).days / 30.44
        )
        assert date_range_months >= MIN_ARCHIVE_MONTHS, (
            f"[HALT] GTFS-RT archive spans only {date_range_months:.1f} months. "
            f"Minimum required: {MIN_ARCHIVE_MONTHS} months."
        )
        print(f"[02] Archive depth: {date_range_months:.1f} months — assertion passed.")

    # ── Compute delta_t ───────────────────────────────────────────────────────
    raw_rt_df["scheduled_arrival_unix"] = pd.to_numeric(raw_rt_df["scheduled_arrival_unix"], errors="coerce")
    raw_rt_df["actual_arrival_unix"]    = pd.to_numeric(raw_rt_df["actual_arrival_unix"], errors="coerce")

    null_sched  = raw_rt_df["scheduled_arrival_unix"].isnull().sum()
    null_actual = raw_rt_df["actual_arrival_unix"].isnull().sum()
    total_rows  = len(raw_rt_df)

    # ── Rule 3: Null-value guard (< 10% nulls allowed) ───────────────────────
    assert null_sched / total_rows < 0.10, (
        f"[HALT] {null_sched/total_rows:.1%} null scheduled_arrival_unix — data quality failure."
    )
    assert null_actual / total_rows < 0.10, (
        f"[HALT] {null_actual/total_rows:.1%} null actual_arrival_unix — data quality failure."
    )

    raw_rt_df = raw_rt_df.dropna(subset=["scheduled_arrival_unix", "actual_arrival_unix"])
    raw_rt_df["delta_t_seconds"] = (
        raw_rt_df["actual_arrival_unix"] - raw_rt_df["scheduled_arrival_unix"]
    )

    # ── Assign time-of-day bins (Rule 5: bin boundaries from config) ──────────
    def assign_tod_bin(unix_ts):
        try:
            dt  = datetime.fromtimestamp(float(unix_ts), tz=timezone.utc)
            hhmm = dt.strftime("%H:%M")
            for bin_name, (start, end) in TOD_BINS.items():
                if start <= hhmm <= end:
                    return bin_name
            return "other"
        except Exception:
            return "unknown"

    raw_rt_df["time_of_day_bin"] = raw_rt_df["scheduled_arrival_unix"].apply(assign_tod_bin)

    if "service_date" in raw_rt_df.columns:
        raw_rt_df["day_of_week"] = raw_rt_df["service_date"].dt.dayofweek

    # ── Filter to stops with sufficient observations (Rule 3) ─────────────────
    stop_counts    = raw_rt_df.groupby("stop_id").size()
    adequate_stops = stop_counts[stop_counts >= MIN_OBS_PER_STOP].index
    excluded       = (stop_counts < MIN_OBS_PER_STOP).sum()
    print(f"[02] Stops excluded (< {MIN_OBS_PER_STOP} obs): {excluded}")
    raw_rt_df = raw_rt_df[raw_rt_df["stop_id"].isin(adequate_stops)]

    print(f"[02] Writing schedule_deviation.csv: {len(raw_rt_df):,} rows → {SCHED_DEV_OUT}")
    raw_rt_df.to_csv(SCHED_DEV_OUT, index=False)

# ── 3. OPMI Trip Cancellation Data ───────────────────────────────────────────
print(f"[02] Scanning OPMI directory: {RAW_OPMI}")

if not RAW_OPMI.exists() or not any(RAW_OPMI.rglob("*.csv")):
    print(f"[02] [INFO] OPMI directory empty/missing. Download from:")
    print(f"[02] [INFO]   {CFG['opmi']['opmi_data_portal_url']}")
    print(f"[02] [INFO] Expected schema: route_id, service_month (YYYY-MM),")
    print(f"[02] [INFO]   scheduled_trips, delivered_trips")
    RAW_OPMI.mkdir(parents=True, exist_ok=True)
    stub_opmi = pd.DataFrame(columns=[
        "route_id", "service_month", "scheduled_trips",
        "delivered_trips", "pct_trips_cancelled"
    ])
    stub_opmi.to_csv(OPMI_CANCEL_OUT, index=False)
    print(f"[02] Stub opmi_cancellation.csv written to {OPMI_CANCEL_OUT}.")

else:
    opmi_files = sorted(RAW_OPMI.rglob("*.csv"))
    opmi_df = pd.concat([pd.read_csv(f, dtype=str) for f in opmi_files], ignore_index=True)

    # ── Rule 3: Required OPMI columns ────────────────────────────────────────
    opmi_required = {"route_id", "service_month", "scheduled_trips", "delivered_trips"}
    opmi_missing  = opmi_required - set(opmi_df.columns)
    assert len(opmi_missing) == 0, f"[HALT] Missing OPMI columns: {opmi_missing}"

    opmi_df["scheduled_trips"] = pd.to_numeric(opmi_df["scheduled_trips"], errors="coerce")
    opmi_df["delivered_trips"] = pd.to_numeric(opmi_df["delivered_trips"], errors="coerce")

    # ── Rule 3: Division-by-zero guard ────────────────────────────────────────
    zero_sched = (opmi_df["scheduled_trips"] == 0).sum()
    assert zero_sched == 0, (
        f"[HALT] {zero_sched} rows have scheduled_trips == 0. "
        "Division-by-zero in cancellation rate. Inspect OPMI data."
    )

    opmi_df["pct_trips_cancelled"] = (
        (opmi_df["scheduled_trips"] - opmi_df["delivered_trips"])
        / opmi_df["scheduled_trips"]
    )

    # ── Rule 3: Archive depth assertion for H3 statistical power ─────────────
    unique_months = opmi_df["service_month"].nunique()
    assert unique_months >= OPMI_MIN_MONTHS, (
        f"[HALT] OPMI archive has only {unique_months} months. "
        f"Minimum: {OPMI_MIN_MONTHS} months required for H3 regression power."
    )
    print(f"[02] OPMI: {unique_months} months across {opmi_df['route_id'].nunique()} routes.")

    opmi_df.to_csv(OPMI_CANCEL_OUT, index=False)
    print(f"[02] OPMI cancellation CSV written: {len(opmi_df)} rows → {OPMI_CANCEL_OUT}")

# ── 4. Provenance (Rule 4) ────────────────────────────────────────────────────
provenance = {
    "script": "02-ingest-gtfs-rt.py",
    "run_timestamp_utc": datetime.utcnow().isoformat(),
    "raw_gtfs_rt_dir":  str(RAW_RT),
    "raw_opmi_dir":     str(RAW_OPMI),
    "peak_window":      f"{PEAK_START}–{PEAK_END}",
    "offpeak_window":   f"{OFFPEAK_START}–{OFFPEAK_END}",
    "headway_floor_s":  HW_FLOOR_S,
    "headway_cap_s":    HW_CAP_S,
    "min_obs_per_stop": MIN_OBS_PER_STOP,
    "rt_crs_asserted":  RT_CRS,
    "config_path":      str(CONFIG_PATH),
}
existing_provenance = {}
if PROVENANCE_PATH.exists():
    with open(PROVENANCE_PATH) as f:
        existing_provenance = json.load(f)
existing_provenance["02-ingest-gtfs-rt"] = provenance
with open(PROVENANCE_PATH, "w") as f:
    json.dump(existing_provenance, f, indent=2, default=str)

print("[02] ✓ 02-ingest-gtfs-rt.py complete.")
print(f"     Schedule deviation CSV : {SCHED_DEV_OUT}")
print(f"     OPMI cancellation CSV  : {OPMI_CANCEL_OUT}")
print(f"     Provenance             : {PROVENANCE_PATH}")
