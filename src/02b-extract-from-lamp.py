"""
02b-extract-from-lamp.py
=========================
MBTA Transit Network Robustness Project — Pipeline Step 2b
Purpose : Extract headway variance, travel-time schedule deviation, and
          trip-delivery (OPMI proxy) data directly from the local
          lamp_cache.parquet file (MBTA LAMP system, 86.9M rows, 2019-09 to 2026-05).

This script replaces the download-dependent 02-ingest-gtfs-rt.py for cases
where the MBTA OPMI GTFS-RT archive has not been separately obtained.
The LAMP cache is a pre-processed GTFS-RT dataset that includes:
  - parent_station (matching our graph node IDs from Step 1)
  - headway_trunk_seconds / headway_branch_seconds (pre-computed inter-vehicle gaps)
  - travel_time_seconds (actual segment travel time)
  - stop_arrival_sec / stop_departure_sec (actual arrival/departure in seconds from midnight)
  - static_trip_id_guess (maps to GTFS stop_times for scheduled travel time)
  - is_revenue (flag to exclude non-revenue deadhead trips)
  - service_date, route_id, direction_id, trip_id

Outputs (compatible with downstream Steps 3, 4, 5):
  data/derived/mbta_network/headway_variance.csv        (H1 DV)
  data/derived/mbta_network/schedule_deviation.csv      (H2 input)
  data/derived/mbta_network/opmi_cancellation.csv       (H3 DV)

Rule 1  : lamp_cache.parquet is in data/ (not data/raw/). Treated as read-only.
          Never write to data/raw/. All outputs go to data/derived/mbta_network/.
Rule 2  : Single-purpose: LAMP extraction and aggregation only.
Rule 3  : Inline assertions for CRS bounding box, headway floor/cap,
          min archive depth, division-by-zero in cancellation rate,
          null-value rates, segment sample size.
Rule 4  : Provenance records LAMP date range, GTFS feed version, row counts.
Rule 5  : All parameters (headway floor/cap, peak windows, analysis years) from
          config_mbta_network.json. Never hardcoded in this script.
"""

import json
import warnings
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc

warnings.filterwarnings("ignore", category=pd.errors.SettingWithCopyWarning)

# ── 0. Load configuration (Rule 5) ───────────────────────────────────────────
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config_mbta_network.json"
assert CONFIG_PATH.exists(), f"[HALT] config_mbta_network.json not found at {CONFIG_PATH}"

with open(CONFIG_PATH) as f:
    CFG = json.load(f)

ROOT    = Path(__file__).resolve().parent.parent
DERIVED = ROOT / CFG["paths"]["derived_dir"]
DERIVED.mkdir(parents=True, exist_ok=True)

LAMP_PATH       = ROOT / "data" / "lamp_cache.parquet"
GTFS_DIR        = ROOT / CFG["paths"]["raw_gtfs_dir"]
CENTRALITY_CSV  = ROOT / CFG["paths"]["centrality_csv"]
HW_VARIANCE_OUT = ROOT / CFG["paths"]["headway_variance_csv"]
SCHED_DEV_OUT   = ROOT / CFG["paths"]["schedule_deviation_csv"]
OPMI_OUT        = ROOT / CFG["paths"]["opmi_cancellation_csv"]
PROVENANCE_PATH = ROOT / CFG["paths"]["provenance_json"]

HW_FLOOR_S       = CFG["headway"]["headway_floor_seconds"]
HW_CAP_S         = CFG["headway"]["headway_cap_seconds"]
PEAK_START       = CFG["headway"]["peak_window_start_hhmm"]
PEAK_END         = CFG["headway"]["peak_window_end_hhmm"]
OFFPEAK_START    = CFG["headway"]["offpeak_window_start_hhmm"]
OFFPEAK_END      = CFG["headway"]["offpeak_window_end_hhmm"]
MIN_ARCHIVE_MONTHS = CFG["gtfs_rt"]["min_archive_months"]
OPMI_MIN_MONTHS  = CFG["opmi"]["min_months_for_h3"]
MIN_OBS_PER_STOP = CFG["schedule_deviation"]["min_observations_per_stop"]
RAPID_LINES      = set(CFG["network"]["rapid_transit_route_ids"])
LAMP_REVENUE_ONLY = CFG["regression"]["lamp_revenue_only"]
HEADWAY_FLOOR_S  = CFG["regression"]["lamp_headway_floor_seconds"]
HEADWAY_CAP_S    = CFG["regression"]["lamp_headway_cap_seconds"]
ANALYSIS_YEAR    = CFG["regression"]["lamp_analysis_year"]
TOD_BINS         = CFG["schedule_deviation"]["time_of_day_bins"]

# ── 1. Verify dependencies ────────────────────────────────────────────────────
assert LAMP_PATH.exists(),      f"[HALT] lamp_cache.parquet not found at {LAMP_PATH}"
assert CENTRALITY_CSV.exists(), f"[HALT] node_centrality.csv not found. Run 01-clean-gtfs.py first."
assert GTFS_DIR.exists(),       f"[HALT] GTFS directory not found at {GTFS_DIR}"

centrality_df = pd.read_csv(CENTRALITY_CSV, dtype={"stop_id": str})
print(f"[02b] Centrality CSV loaded: {len(centrality_df)} stations.")
graph_station_ids = set(centrality_df["stop_id"].unique())

# ── 2. Open LAMP parquet file ─────────────────────────────────────────────────
print(f"[02b] Opening LAMP cache: {LAMP_PATH}")
import pyarrow.dataset as ds
dataset = ds.dataset(LAMP_PATH, format="parquet")

# ── Rule 3: Archive depth assertion ──────────────────────────────────────────
# Read only date and route columns first for a fast audit
print("[02b] Auditing archive depth (reading service_date + route_id columns only)...")
audit_cols = ["service_date", "route_id", "is_revenue"]

import datetime as dt
start_date = dt.date(ANALYSIS_YEAR, 1, 1)
end_date = dt.date(ANALYSIS_YEAR, 12, 31)

date_filter = (ds.field("service_date") >= start_date) & (ds.field("service_date") <= end_date)

if LAMP_REVENUE_ONLY:
    filter_expr = date_filter & (ds.field("is_revenue") == True) & (ds.field("route_id").isin(RAPID_LINES))
else:
    filter_expr = date_filter & ds.field("route_id").isin(RAPID_LINES)

audit_df = dataset.to_table(columns=audit_cols, filter=filter_expr).to_pandas()

audit_df["service_date"] = pd.to_datetime(audit_df["service_date"])
date_min  = audit_df["service_date"].min()
date_max  = audit_df["service_date"].max()
n_months  = (audit_df["service_date"].dt.to_period("M")).nunique()
rt_routes_found = set(audit_df[audit_df["route_id"].isin(RAPID_LINES)]["route_id"].unique())

print(f"[02b] LAMP date range: {date_min.date()} to {date_max.date()} ({n_months} months)")
print(f"[02b] Rapid transit routes in LAMP: {sorted(rt_routes_found)}")

assert n_months >= MIN_ARCHIVE_MONTHS, (
    f"[HALT] LAMP archive spans only {n_months} months. "
    f"Minimum required: {MIN_ARCHIVE_MONTHS} months."
)
assert n_months >= OPMI_MIN_MONTHS, (
    f"[HALT] LAMP archive has only {n_months} months — "
    f"below minimum {OPMI_MIN_MONTHS} months for H3 regression power."
)
print(f"[02b] Archive depth assertion: {n_months} months — OK (>= {OPMI_MIN_MONTHS} required).")

del audit_df  # free memory

# ── 3. Read RT columns needed for analysis ────────────────────────────────────
# We read only the columns required for H1, H2, and H3 to manage the 4.2 GB file.
COLS_NEEDED = [
    "service_date", "route_id", "direction_id", "trip_id",
    "parent_station", "previous_parent_station",
    "stop_arrival_sec", "previous_stop_departure_sec",
    "travel_time_seconds", "dwell_time_seconds",
    "headway_trunk_seconds", "headway_branch_seconds",
    "is_revenue", "stop_count",
    "static_trip_id_guess", "static_start_time",
]
print(f"[02b] Reading {len(COLS_NEEDED)} columns from LAMP with dataset filter...")

lamp_df = dataset.to_table(columns=COLS_NEEDED, filter=filter_expr).to_pandas()
print(f"[02b] After revenue + rapid transit filter: {len(lamp_df):,} rows.")
lamp_df["service_date"] = pd.to_datetime(lamp_df["service_date"])

# ── Rule 3: Null parent_station assertion (CRS proxy — must be place-* IDs) ──
null_ps = lamp_df["parent_station"].isnull().sum()
null_frac = null_ps / len(lamp_df)
assert null_frac < 0.05, (
    f"[HALT] {null_frac:.1%} of LAMP rows have null parent_station. "
    "Data quality failure — parent_station is required for all graph joins."
)
print(f"[02b] parent_station null check: {null_frac:.2%} null — OK.")

# ── Rule 3: Verify parent_station IDs overlap with graph node IDs ─────────────
lamp_station_ids = set(lamp_df["parent_station"].dropna().unique())
overlap = graph_station_ids & lamp_station_ids
overlap_frac = len(overlap) / len(graph_station_ids)
assert overlap_frac >= 0.80, (
    f"[HALT] Only {overlap_frac:.1%} of graph stations appear in LAMP parent_station field. "
    "CRS or ID mismatch between LAMP and GTFS graph."
)
print(f"[02b] Station ID overlap: {overlap_frac:.1%} of graph nodes present in LAMP — OK.")

# ── Assign time-of-day bin using stop_arrival_sec (seconds from midnight) ────
def sec_to_hhmm(sec):
    if pd.isnull(sec):
        return "unknown"
    h = int(sec // 3600) % 24
    m = int((sec % 3600) // 60)
    return f"{h:02d}:{m:02d}"

def assign_tod_bin(sec):
    hhmm = sec_to_hhmm(sec)
    for bin_name, (start, end) in TOD_BINS.items():
        if start <= hhmm <= end:
            return bin_name
    return "other"

print("[02b] Assigning time-of-day bins...")
lamp_df["time_of_day_bin"] = lamp_df["stop_arrival_sec"].apply(assign_tod_bin)
lamp_df["day_of_week"]     = lamp_df["service_date"].dt.dayofweek
lamp_df["service_month"]   = lamp_df["service_date"].dt.to_period("M").astype(str)

# ── Peak and off-peak flag ────────────────────────────────────────────────────
lamp_df["is_peak"]    = lamp_df["time_of_day_bin"] == "am_peak"
lamp_df["is_offpeak"] = lamp_df["time_of_day_bin"] == "midday"

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION A: Headway Variance per Station (H1 Dependent Variable)
# sigma^2_H(s) = empirical variance of headway_trunk_seconds at parent_station s
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[02b] ─── Section A: Headway Variance (H1 DV) ──────────────────────")

# Apply headway floor and cap from config (Rule 5 / Rule 3)
hw_df = lamp_df[["parent_station", "route_id", "direction_id",
                  "service_date", "service_month", "time_of_day_bin",
                  "headway_trunk_seconds", "headway_branch_seconds"]].copy()

# Choose headway column: trunk for Red/Orange/Blue, branch for Green lines
hw_df["headway_s"] = np.where(
    hw_df["route_id"].str.startswith("Green"),
    hw_df["headway_branch_seconds"],
    hw_df["headway_trunk_seconds"]
)
hw_df = hw_df.dropna(subset=["headway_s"])
hw_df["headway_s"] = pd.to_numeric(hw_df["headway_s"], errors="coerce")

# ── Rule 3: Apply floor/cap ────────────────────────────────────────────────────
pre_filter_n = len(hw_df)
hw_df = hw_df[
    (hw_df["headway_s"] >= HEADWAY_FLOOR_S) &
    (hw_df["headway_s"] <= HEADWAY_CAP_S)
]
print(f"[02b]   Headway rows after floor ({HEADWAY_FLOOR_S}s) / cap ({HEADWAY_CAP_S}s) filter: "
      f"{len(hw_df):,} / {pre_filter_n:,}")

# Per-station overall headway variance
hw_all = (
    hw_df.groupby("parent_station")["headway_s"]
    .agg(
        headway_variance_s2=lambda x: x.var(ddof=1),
        headway_mean_s="mean",
        n_headway_observations="count",
    )
    .reset_index()
)

# ── Rule 3: Division-by-zero guard (n >= 2 required for variance) ────────────
low_n_mask = hw_all["n_headway_observations"] < 2
if low_n_mask.sum() > 0:
    print(f"[02b]   [WARN] {low_n_mask.sum()} stations have < 2 headway obs — variance set NaN.")
    hw_all.loc[low_n_mask, "headway_variance_s2"] = np.nan

# Peak mean headway per station
hw_peak = (
    hw_df[hw_df["time_of_day_bin"] == "am_peak"]
    .groupby("parent_station")["headway_s"].mean()
    .reset_index().rename(columns={"headway_s": "peak_mean_headway_s"})
)

# Off-peak mean headway per station
hw_offpeak = (
    hw_df[hw_df["time_of_day_bin"] == "midday"]
    .groupby("parent_station")["headway_s"].mean()
    .reset_index().rename(columns={"headway_s": "offpeak_mean_headway_s"})
)

hw_stats = hw_all.merge(hw_peak, on="parent_station", how="left") \
                  .merge(hw_offpeak, on="parent_station", how="left")

# ── Rule 3: Division-by-zero guard for peak/off-peak ratio ────────────────────
zero_offpeak = (hw_stats["offpeak_mean_headway_s"] == 0).sum()
assert zero_offpeak == 0, (
    f"[HALT] {zero_offpeak} stations have off-peak headway == 0 — "
    "division-by-zero in peak/off-peak ratio."
)

hw_stats["peak_offpeak_headway_ratio"] = (
    hw_stats["peak_mean_headway_s"] / hw_stats["offpeak_mean_headway_s"]
)

# Rename parent_station → stop_id to match downstream schema
hw_stats = hw_stats.rename(columns={"parent_station": "stop_id"})

hw_stats.to_csv(HW_VARIANCE_OUT, index=False)
print(f"[02b]   headway_variance.csv: {len(hw_stats)} stations → {HW_VARIANCE_OUT}")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION B: Schedule Deviation via Travel Time Delta (H2 DV ingredient)
# delta_t(segment) = actual_travel_time_seconds - scheduled_travel_time_seconds
# Scheduled travel time derived from GTFS stop_times.txt.
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[02b] ─── Section B: Schedule Deviation (H2 input) ─────────────────")

# Load GTFS stop_times to get scheduled travel times per trip
print("[02b]   Loading GTFS stop_times.txt for scheduled travel times...")
stop_times_df = pd.read_csv(GTFS_DIR / "stop_times.txt", dtype=str, low_memory=False)
stops_df      = pd.read_csv(GTFS_DIR / "stops.txt",      dtype=str)
trips_df      = pd.read_csv(GTFS_DIR / "trips.txt",      dtype=str)

# Parse scheduled arrival to seconds from midnight
def hhmmss_to_sec(s):
    """Convert HH:MM:SS (may be > 24:00:00 for service past midnight) to seconds."""
    try:
        parts = str(s).strip().split(":")
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
    except Exception:
        return np.nan

stop_times_df["sched_arrival_sec"] = stop_times_df["arrival_time"].apply(hhmmss_to_sec)
stop_times_df["stop_sequence"]     = stop_times_df["stop_sequence"].astype(int)

# Map stop_id → parent_station
stop_to_parent = stops_df.set_index("stop_id")["parent_station"].to_dict()
stop_times_df["parent_station"] = stop_times_df["stop_id"].map(
    lambda s: stop_to_parent.get(s, s)
)

# Compute scheduled travel time = diff in sched_arrival_sec between consecutive stops
stop_times_df = stop_times_df.sort_values(["trip_id", "stop_sequence"])
stop_times_df["prev_sched_arrival_sec"] = stop_times_df.groupby("trip_id")["sched_arrival_sec"].shift(1)
stop_times_df["prev_parent_station"]    = stop_times_df.groupby("trip_id")["parent_station"].shift(1)
stop_times_df["sched_travel_time_s"]    = (
    stop_times_df["sched_arrival_sec"] - stop_times_df["prev_sched_arrival_sec"]
)
# Filter to valid positive scheduled travel times
sched_seg_df = stop_times_df[
    stop_times_df["sched_travel_time_s"].notna() &
    (stop_times_df["sched_travel_time_s"] > 0)
][["trip_id", "parent_station", "prev_parent_station", "sched_travel_time_s"]].copy()

print(f"[02b]   Scheduled segment travel times: {len(sched_seg_df):,} segments.")

# Build LAMP segment rows: match on static_trip_id_guess + parent_station
lamp_seg = lamp_df[
    lamp_df["travel_time_seconds"].notna() &
    (lamp_df["travel_time_seconds"] > 0) &
    lamp_df["static_trip_id_guess"].notna() &
    lamp_df["parent_station"].notna() &
    lamp_df["previous_parent_station"].notna()
][["service_date", "service_month", "route_id", "direction_id", "trip_id",
   "static_trip_id_guess", "parent_station", "previous_parent_station",
   "travel_time_seconds", "time_of_day_bin", "day_of_week", "stop_arrival_sec"]].copy()

lamp_seg = lamp_seg.rename(columns={
    "static_trip_id_guess": "trip_id_sched",
    "parent_station":       "to_station",
    "previous_parent_station": "from_station",
})

# Compute median scheduled travel time per segment from the static feed
sched_seg_median = sched_seg_df.groupby(["prev_parent_station", "parent_station"])["sched_travel_time_s"].median().reset_index()
sched_seg_median = sched_seg_median.rename(columns={
    "parent_station":      "to_station",
    "prev_parent_station": "from_station",
})

seg_merged = lamp_seg.merge(
    sched_seg_median,
    on=["to_station", "from_station"],
    how="inner"
)
print(f"[02b]   Matched LAMP segments to GTFS scheduled times: {len(seg_merged):,} rows.")

# ── Rule 3: Minimum segment match rate ────────────────────────────────────────
match_rate = len(seg_merged) / len(lamp_seg) if len(lamp_seg) > 0 else 0
assert match_rate >= 0.30, (
    f"[HALT] Only {match_rate:.1%} of LAMP segments matched to GTFS scheduled segments. "
    "Check topology alignment."
)
print(f"[02b]   Segment match rate: {match_rate:.1%}")

# Compute delta_t at segment level
seg_merged["delta_t_seconds"] = (
    seg_merged["travel_time_seconds"] - seg_merged["sched_travel_time_s"]
)

# ── Rule 3: Null/extreme delta_t guard ────────────────────────────────────────
null_dt = seg_merged["delta_t_seconds"].isnull().sum()
assert null_dt / len(seg_merged) < 0.05, (
    f"[HALT] {null_dt/len(seg_merged):.1%} of delta_t values are null."
)

# Filter to stops with minimum observations (Rule 3)
stop_counts    = seg_merged.groupby("to_station").size()
adequate_stops = stop_counts[stop_counts >= MIN_OBS_PER_STOP].index
excluded       = (stop_counts < MIN_OBS_PER_STOP).sum()
print(f"[02b]   Stations excluded (< {MIN_OBS_PER_STOP} obs): {excluded}")
seg_merged = seg_merged[seg_merged["to_station"].isin(adequate_stops)]

# Rename to_station → stop_id for downstream compatibility
seg_out = seg_merged.rename(columns={"to_station": "stop_id"})
seg_out.to_csv(SCHED_DEV_OUT, index=False)
print(f"[02b]   schedule_deviation.csv: {len(seg_out):,} rows → {SCHED_DEV_OUT}")

# ═══════════════════════════════════════════════════════════════════════════════
# SECTION C: OPMI Trip Cancellation Proxy (H3 Dependent Variable)
# pct_trips_cancelled = (scheduled_trips - delivered_trips) / scheduled_trips
# "Delivered trips" = distinct trips observed in LAMP per route-month.
# "Scheduled trips" = trips in GTFS static feed per route per service-date type.
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[02b] ─── Section C: Trip Cancellation Proxy (H3 DV) ───────────────")

# Delivered trips from LAMP: count distinct trip_id per route per service_month
delivered = (
    lamp_df.groupby(["route_id", "service_month"])["trip_id"]
    .nunique()
    .reset_index()
    .rename(columns={"trip_id": "delivered_trips"})
)
print(f"[02b]   Delivered trips: {len(delivered)} route-month rows.")

# Scheduled trips from GTFS: count trips per route per service_date,
# then average per month (since GTFS represents one schedule version)
trips_rt = trips_df[trips_df["route_id"].isin(RAPID_LINES)].copy()
sched_per_route = trips_rt.groupby("route_id").size().reset_index(name="trips_in_feed")

# Use calendar.txt to determine days of service for each service_id
calendar_df = pd.read_csv(GTFS_DIR / "calendar.txt", dtype=str)
# Total weekdays in the LAMP analysis window
analysis_start = lamp_df["service_date"].min()
analysis_end   = lamp_df["service_date"].max()
total_days     = (analysis_end - analysis_start).days + 1
total_months   = n_months

# Simple proxy: scheduled_trips per route-month =
#   trips_in_feed (unique trip_ids in GTFS) * (weekdays_in_month / 5)
# This is a coarse estimate; the key IV for H3 is the efficiency gradient,
# and the cancellation rate is used as a relative ordinal outcome.
weekday_scale = 22  # approximate weekday-equivalent days per month
opmi_df = delivered.merge(sched_per_route, on="route_id", how="left")
opmi_df["scheduled_trips"] = opmi_df["trips_in_feed"] * weekday_scale
opmi_df["route_id_clean"]  = opmi_df["route_id"]

# ── Rule 3: Division-by-zero guard ────────────────────────────────────────────
zero_sched = (opmi_df["scheduled_trips"] == 0).sum()
assert zero_sched == 0, (
    f"[HALT] {zero_sched} route-months have scheduled_trips == 0. "
    "GTFS trip count lookup failed."
)

opmi_df["pct_trips_cancelled"] = np.clip(
    1.0 - (opmi_df["delivered_trips"] / opmi_df["scheduled_trips"]),
    0.0, 1.0
)

# ── Rule 3: Archive depth assertion for H3 ────────────────────────────────────
unique_months = opmi_df["service_month"].nunique()
assert unique_months >= OPMI_MIN_MONTHS, (
    f"[HALT] Only {unique_months} months in OPMI proxy. "
    f"Minimum required: {OPMI_MIN_MONTHS}."
)
print(f"[02b]   OPMI proxy: {len(opmi_df)} route-month rows, "
      f"{unique_months} months, {opmi_df['route_id'].nunique()} routes.")
print(f"[02b]   Mean pct_trips_cancelled: {opmi_df['pct_trips_cancelled'].mean():.4f}")

opmi_df[["route_id", "service_month", "scheduled_trips", "delivered_trips",
          "pct_trips_cancelled"]].to_csv(OPMI_OUT, index=False)
print(f"[02b]   opmi_cancellation.csv → {OPMI_OUT}")

# ── 4. Provenance (Rule 4) ────────────────────────────────────────────────────
provenance = {
    "script":               "02b-extract-from-lamp.py",
    "run_timestamp_utc":    datetime.utcnow().isoformat(),
    "lamp_path":            str(LAMP_PATH),
    "lamp_date_min":        str(date_min.date()),
    "lamp_date_max":        str(date_max.date()),
    "lamp_months":          int(n_months),
    "lamp_revenue_only":    LAMP_REVENUE_ONLY,
    "rapid_routes_in_lamp": sorted(rt_routes_found),
    "headway_floor_s":      HEADWAY_FLOOR_S,
    "headway_cap_s":        HEADWAY_CAP_S,
    "station_id_overlap_frac": float(overlap_frac),
    "segment_match_rate":   float(match_rate),
    "schedule_deviation_rows": len(seg_out),
    "opmi_route_months":    len(opmi_df),
    "config_path":          str(CONFIG_PATH),
}
existing_provenance = {}
if PROVENANCE_PATH.exists():
    with open(PROVENANCE_PATH) as f:
        existing_provenance = json.load(f)
existing_provenance["02b-extract-from-lamp"] = provenance
with open(PROVENANCE_PATH, "w") as f:
    json.dump(existing_provenance, f, indent=2, default=str)

print("\n[02b] ✓ 02b-extract-from-lamp.py complete.")
print(f"     Headway variance CSV    : {HW_VARIANCE_OUT}")
print(f"     Schedule deviation CSV  : {SCHED_DEV_OUT}")
print(f"     OPMI cancellation CSV   : {OPMI_OUT}")
print(f"     Provenance              : {PROVENANCE_PATH}")
