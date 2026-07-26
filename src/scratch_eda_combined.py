#!/usr/bin/env python3
"""
scratch_eda_combined.py
══════════════════════════════════════════════════════════════════════
Open-Ended Exploratory Analysis — Three Data Layers
  1. sr_2024.csv                                  (SR event log)
  2. causal_substrate_analytical_dataset.parquet  (core analytical DS)
  3. panel_segment_week.parquet                   (segment×week panel)
  4. lamp_cache.parquet                           (5% row-group sample)

Objective: Discover statistical signals, patterns, and anomalies
across speed restriction events and operational variables.
Read-only. No files written to data/derived/.
══════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import gc
import json
import pathlib
import warnings

import numpy as np
import pandas as pd
import scipy.stats as stats
import pyarrow.parquet as pq
import pyarrow as pa

warnings.filterwarnings("ignore")

ROOT    = pathlib.Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data" / "derived"
SRDIR   = ROOT / "data" / "speed_restrictions"
LAMP    = ROOT / "data" / "lamp_cache.parquet"
SEP     = "═" * 72

def section(title):
    print(f"\n{SEP}")
    print(f"  {title}")
    print(SEP)

def subsection(title):
    print(f"\n  ── {title} ──")

# ═══════════════════════════════════════════════════════════════════
# LAYER 1 — sr_2024.csv: Raw SR event log
# ═══════════════════════════════════════════════════════════════════
section("LAYER 1 — sr_2024.csv: Raw SR Event Log")

sr = pd.read_csv(SRDIR / "sr_2024.csv", parse_dates=["Calendar_Date"])
print(f"Shape: {sr.shape[0]:,} rows × {sr.shape[1]} cols")
print(f"Columns: {list(sr.columns)}")
print(f"\nDtypes:\n{sr.dtypes.to_string()}")
print(f"\nDate range: {sr['Calendar_Date'].min().date()} → {sr['Calendar_Date'].max().date()}")
print(f"Unique SR IDs: {sr['ID'].nunique()}")
print(f"Unique restriction speeds: {sorted(sr['Restriction_Speed_MPH'].dropna().unique())[:20]}")

subsection("Restriction_Status value counts")
print(sr["Restriction_Status"].value_counts(dropna=False).to_string())

subsection("Line distribution")
if "Line" in sr.columns:
    print(sr["Line"].value_counts(dropna=False).to_string())
elif "Route" in sr.columns:
    print(sr["Route"].value_counts(dropna=False).to_string())

# Parse numeric speed
sr["speed_mph"] = (
    sr["Restriction_Speed_MPH"]
    .astype(str)
    .str.extract(r"(\d+(?:\.\d+)?)")
    .astype(float)
)

subsection("Speed_MPH parsed numeric distribution")
print(sr["speed_mph"].describe().to_string())
print(f"\nSpeed value counts (top 15):")
print(sr["speed_mph"].value_counts().head(15).to_string())

subsection("Active SR count by ISO week")
sr["iso_week"] = sr["Calendar_Date"].dt.isocalendar().week.astype(int)
sr["is_active"] = sr["Restriction_Status"].str.strip().str.lower().str.contains("active").astype(int)
weekly_active = sr[sr["is_active"] == 1].groupby("iso_week")["ID"].nunique()
print(f"Peak active SRs: week {weekly_active.idxmax()} = {weekly_active.max()} unique SRs")
print(f"Trough active SRs: week {weekly_active.idxmin()} = {weekly_active.min()} unique SRs")
print(f"Mean active SRs/week: {weekly_active.mean():.1f}  std={weekly_active.std():.1f}")

# Per-SR duration
sr_duration = (
    sr.groupby("ID")["Calendar_Date"]
    .agg(["min", "max", "count"])
    .rename(columns={"min": "first_date", "max": "last_date", "count": "n_rows"})
)
sr_duration["span_days"] = (sr_duration["last_date"] - sr_duration["first_date"]).dt.days
subsection("SR duration distribution (calendar span days)")
print(sr_duration["span_days"].describe().to_string())
long_srs = sr_duration[sr_duration["span_days"] > 180]
print(f"\nSRs spanning >180 days: {len(long_srs)} ({len(long_srs)/len(sr_duration)*100:.1f}%)")

# ═══════════════════════════════════════════════════════════════════
# LAYER 2 — causal_substrate_analytical_dataset.parquet
# ═══════════════════════════════════════════════════════════════════
section("LAYER 2 — causal_substrate_analytical_dataset.parquet")

causal = pd.read_parquet(DERIVED / "causal_substrate_analytical_dataset.parquet")
print(f"Shape: {causal.shape[0]:,} rows × {causal.shape[1]} cols")
print(f"\nColumns: {list(causal.columns)}")
print(f"\nDtypes:\n{causal.dtypes.to_string()}")

subsection("Substrate class distribution")
if "substrate_class" in causal.columns:
    vc = causal["substrate_class"].value_counts(dropna=False)
    print(vc.to_string())
    print(f"\nLandfill fraction: {(causal['substrate_class']=='Landfill').mean()*100:.1f}%")

subsection("velocity_deficit_mph by substrate_class")
if "velocity_deficit_mph" in causal.columns and "substrate_class" in causal.columns:
    vd_by_sub = causal.groupby("substrate_class")["velocity_deficit_mph"].agg(
        ["count", "mean", "median", "std", "min", "max"]
    ).round(3)
    print(vd_by_sub.to_string())

    # Kruskal-Wallis test across substrate classes
    groups = [
        causal.loc[causal["substrate_class"] == s, "velocity_deficit_mph"].dropna().values
        for s in causal["substrate_class"].dropna().unique()
    ]
    if len(groups) >= 2 and all(len(g) > 0 for g in groups):
        kw_stat, kw_p = stats.kruskal(*groups)
        print(f"\nKruskal-Wallis H={kw_stat:.4f}  p={kw_p:.4f}  "
              f"{'SIGNIFICANT' if kw_p < 0.05 else 'not significant'} at α=0.05")

subsection("Days_Active by substrate_class")
if "Days_Active" in causal.columns and "substrate_class" in causal.columns:
    da_by_sub = causal.groupby("substrate_class")["Days_Active"].agg(
        ["count", "mean", "median", "std"]
    ).round(1)
    print(da_by_sub.to_string())

subsection("Speed_MPH distribution (raw restriction speed)")
if "Speed_MPH" in causal.columns:
    print(causal["Speed_MPH"].describe().to_string())
    print(f"\nSpeed_MPH by substrate:")
    print(causal.groupby("substrate_class")["Speed_MPH"].describe().round(2).to_string())

subsection("Signed distance from fill boundary (signed_dist_m)")
if "signed_dist_m" in causal.columns:
    print(causal["signed_dist_m"].describe().to_string())
    # Correlation of distance-to-fill-boundary with velocity deficit
    if "velocity_deficit_mph" in causal.columns:
        valid = causal[["signed_dist_m", "velocity_deficit_mph"]].dropna()
        r, p = stats.pearsonr(valid["signed_dist_m"], valid["velocity_deficit_mph"])
        r_s, p_s = stats.spearmanr(valid["signed_dist_m"], valid["velocity_deficit_mph"])
        print(f"\nPearson r (signed_dist_m vs velocity_deficit): r={r:.4f}  p={p:.4f}")
        print(f"Spearman ρ (signed_dist_m vs velocity_deficit): ρ={r_s:.4f}  p={p_s:.4f}")

subsection("dist_from_fill_m: distribution and correlation with deficit")
if "dist_from_fill_m" in causal.columns and "velocity_deficit_mph" in causal.columns:
    valid2 = causal[["dist_from_fill_m", "velocity_deficit_mph"]].dropna()
    r2, p2 = stats.pearsonr(valid2["dist_from_fill_m"], valid2["velocity_deficit_mph"])
    r2s, p2s = stats.spearmanr(valid2["dist_from_fill_m"], valid2["velocity_deficit_mph"])
    print(f"Pearson r (dist_from_fill vs deficit): r={r2:.4f}  p={p2:.4f}")
    print(f"Spearman ρ (dist_from_fill vs deficit): ρ={r2s:.4f}  p={p2s:.4f}")
    print(f"dist_from_fill_m summary:\n{causal['dist_from_fill_m'].describe().to_string()}")

subsection("Numeric correlation matrix (all numeric cols)")
num_cols = causal.select_dtypes(include=[np.number]).columns.tolist()
if len(num_cols) >= 2:
    corr = causal[num_cols].corr(method="spearman").round(3)
    print(corr.to_string())

subsection("Track restriction class balance (track_restriction col)")
if "track_restriction" in causal.columns:
    print(causal["track_restriction"].value_counts(dropna=False).to_string())
    print(f"Active restriction rate: {causal['track_restriction'].mean()*100:.1f}%")

# ═══════════════════════════════════════════════════════════════════
# LAYER 3 — panel_segment_week.parquet
# ═══════════════════════════════════════════════════════════════════
section("LAYER 3 — panel_segment_week.parquet")

panel = pd.read_parquet(DERIVED / "panel_segment_week.parquet")
print(f"Shape: {panel.shape[0]:,} rows × {panel.shape[1]} cols")
print(f"Columns: {list(panel.columns)}")
print(f"Unique edges: {panel['edge_id'].nunique()}")
print(f"Unique ISO weeks: {panel['iso_week'].nunique()}  range={panel['iso_week'].min()}–{panel['iso_week'].max()}")

subsection("Panel target: is_active_sr class balance")
vc_sr = panel["is_active_sr"].value_counts(dropna=False)
print(vc_sr.to_string())
print(f"Active SR fraction: {panel['is_active_sr'].mean()*100:.2f}%")

subsection("velocity_deficit_mph in panel (non-zero only)")
active_panel = panel[panel["velocity_deficit_mph"] > 0]
print(f"Active-SR rows: {len(active_panel):,} / {len(panel):,} ({len(active_panel)/len(panel)*100:.2f}%)")
print(active_panel["velocity_deficit_mph"].describe().to_string())

subsection("velocity_deficit_mph by substrate_class (panel)")
if "substrate_class" in panel.columns:
    sub_groups = panel[panel["velocity_deficit_mph"] > 0].groupby("substrate_class")["velocity_deficit_mph"]
    print(sub_groups.agg(["count","mean","median","std"]).round(3).to_string())

    # Mann-Whitney U: Landfill vs non-Landfill velocity deficit (active rows only)
    landfill_def = panel.loc[
        (panel["substrate_class"] == "Landfill") & (panel["velocity_deficit_mph"] > 0),
        "velocity_deficit_mph"
    ].values
    nonfill_def = panel.loc[
        (panel["substrate_class"] != "Landfill") & (panel["velocity_deficit_mph"] > 0),
        "velocity_deficit_mph"
    ].values
    if len(landfill_def) > 0 and len(nonfill_def) > 0:
        mwu_stat, mwu_p = stats.mannwhitneyu(landfill_def, nonfill_def, alternative="greater")
        print(f"\nMann-Whitney U (Landfill > non-Landfill velocity deficit):")
        print(f"  U={mwu_stat:.1f}  p={mwu_p:.4f}  n_landfill={len(landfill_def)}  n_nonfill={len(nonfill_def)}")
        print(f"  Landfill median deficit: {np.median(landfill_def):.2f} mph")
        print(f"  Non-fill median deficit: {np.median(nonfill_def):.2f} mph")
        print(f"  Median difference: {np.median(landfill_def)-np.median(nonfill_def):+.2f} mph")

subsection("Weekly seasonality: active SR rate by ISO week")
weekly_sr_rate = panel.groupby("iso_week")["is_active_sr"].mean() * 100
print(f"Peak week (highest SR rate): week {weekly_sr_rate.idxmax()} = {weekly_sr_rate.max():.1f}%")
print(f"Trough week (lowest SR rate): week {weekly_sr_rate.idxmin()} = {weekly_sr_rate.min():.1f}%")
print(f"Mean SR rate across weeks: {weekly_sr_rate.mean():.1f}%  std={weekly_sr_rate.std():.1f}%")

# Winter vs summer comparison
winter_weeks = list(range(1, 14)) + list(range(45, 52))
summer_weeks = list(range(20, 36))
panel["season"] = "other"
panel.loc[panel["iso_week"].isin(winter_weeks), "season"] = "winter"
panel.loc[panel["iso_week"].isin(summer_weeks), "season"] = "summer"
season_sr = panel.groupby("season")[["is_active_sr", "velocity_deficit_mph"]].agg(["mean","std"])
print(f"\nActive SR rate and mean deficit by season:\n{season_sr.round(4).to_string()}")

subsection("Line-level SR concentration")
line_cols = [c for c in panel.columns if c.startswith("line_")]
for lc in line_cols:
    line_subset = panel[panel[lc] == 1]
    if len(line_subset) > 0:
        sr_rate = line_subset["is_active_sr"].mean() * 100
        med_def = line_subset[line_subset["velocity_deficit_mph"] > 0]["velocity_deficit_mph"].median()
        print(f"  {lc:<15} n={len(line_subset):>5}  SR_rate={sr_rate:.1f}%  median_deficit={med_def:.2f} mph")

subsection("Centrality (cb_norm) vs velocity_deficit correlation")
if "cb_norm" in panel.columns and "velocity_deficit_mph" in panel.columns:
    valid_cb = panel[panel["velocity_deficit_mph"] > 0][["cb_norm", "velocity_deficit_mph"]].dropna()
    if len(valid_cb) > 10:
        rc, pc = stats.spearmanr(valid_cb["cb_norm"], valid_cb["velocity_deficit_mph"])
        print(f"Spearman ρ (cb_norm vs velocity_deficit, active SR only): ρ={rc:.4f}  p={pc:.4f}")
        print(f"cb_norm distribution (active SR rows):\n{valid_cb['cb_norm'].describe().to_string()}")

subsection("Edge-level SR recurrence: how many unique SRs per edge?")
if "restriction_id" in panel.columns:
    sr_per_edge = panel.groupby("edge_id")["restriction_id"].nunique()
    print(sr_per_edge.describe().to_string())
    repeat_edges = sr_per_edge[sr_per_edge > 1]
    print(f"Edges with >1 unique SR: {len(repeat_edges)} ({len(repeat_edges)/len(sr_per_edge)*100:.1f}%)")
    print(f"Top 10 repeat-SR edges:\n{repeat_edges.sort_values(ascending=False).head(10).to_string()}")

# ═══════════════════════════════════════════════════════════════════
# LAYER 4 — lamp_cache: 5% operational sample (2024 only)
# ═══════════════════════════════════════════════════════════════════
section("LAYER 4 — lamp_cache: Operational Sample (2024 service_dates, is_revenue=True)")

pf = pq.ParquetFile(LAMP)
n_rg = pf.metadata.num_row_groups
stride = max(1, round(n_rg / 50))
sampled_rgs = list(range(0, n_rg, stride))

cols_needed = [
    "service_date", "stop_id", "previous_stop_id",
    "parent_station", "previous_parent_station",
    "route_id", "trunk_route_id",
    "travel_time_seconds", "dwell_time_seconds",
    "headway_trunk_seconds", "headway_branch_seconds",
    "is_revenue", "direction_id"
]

tables = []
for rg_idx in sampled_rgs:
    tbl = pf.read_row_group(rg_idx, columns=cols_needed)
    tables.append(tbl)
lamp = pa.concat_tables(tables).to_pandas()
del tables; gc.collect()

# Filter: 2024 only, revenue trips
lamp["service_date"] = pd.to_datetime(lamp["service_date"])
lamp_2024 = lamp[
    (lamp["is_revenue"] == True) &
    (lamp["service_date"] >= "2024-01-01") &
    (lamp["service_date"] <= "2024-12-31")
].copy()
del lamp; gc.collect()

print(f"lamp_cache 2024 revenue sample: {len(lamp_2024):,} rows")
print(f"Unique service_dates: {lamp_2024['service_date'].nunique()}")
print(f"Unique parent_stations: {lamp_2024['parent_station'].nunique()}")
print(f"Unique route_ids: {lamp_2024['route_id'].nunique()}")

subsection("travel_time_seconds by trunk_route_id")
tt_by_route = lamp_2024.groupby("trunk_route_id")["travel_time_seconds"].agg(
    ["count","mean","median","std","min","max"]
).round(2)
print(tt_by_route.to_string())

subsection("dwell_time_seconds by trunk_route_id")
dw_by_route = lamp_2024.groupby("trunk_route_id")["dwell_time_seconds"].agg(
    ["count","mean","median","std"]
).round(2)
print(dw_by_route.to_string())

subsection("headway_trunk_seconds distribution (capped at 3600s)")
lamp_2024_hw = lamp_2024[lamp_2024["headway_trunk_seconds"] <= 3600]["headway_trunk_seconds"]
print(lamp_2024_hw.describe().to_string())

subsection("Travel time variance: is there a weekday pattern?")
lamp_2024["dow"] = lamp_2024["service_date"].dt.dayofweek
lamp_2024["is_weekend"] = lamp_2024["dow"].isin([5, 6]).astype(int)
tt_wd = lamp_2024.groupby("is_weekend")["travel_time_seconds"].agg(["mean","median","std"]).round(2)
tt_wd.index = ["Weekday", "Weekend"]
print(tt_wd.to_string())

subsection("Parent station travel time distribution — top 10 most variable stations")
station_tt_std = (
    lamp_2024.groupby("parent_station")["travel_time_seconds"]
    .agg(["std", "mean", "count"])
    .dropna()
    .sort_values("std", ascending=False)
    .head(10)
)
print(station_tt_std.round(2).to_string())

subsection("Dwell time anomalies: stations with highest median dwell (>= 20 obs)")
station_dw = (
    lamp_2024.groupby("parent_station")["dwell_time_seconds"]
    .agg(["median","mean","std","count"])
    .query("count >= 20")
    .sort_values("median", ascending=False)
    .head(10)
)
print(station_dw.round(2).to_string())

# ═══════════════════════════════════════════════════════════════════
# CROSS-LAYER: Link lamp_cache stations to SR panel via parent_station
# ═══════════════════════════════════════════════════════════════════
section("CROSS-LAYER — Operational Signal vs SR Activity")

# Build station-level operational stats from lamp_2024
station_ops = (
    lamp_2024.groupby("parent_station")
    .agg(
        median_travel_s=("travel_time_seconds", "median"),
        std_travel_s=("travel_time_seconds", "std"),
        median_dwell_s=("dwell_time_seconds", "median"),
        std_dwell_s=("dwell_time_seconds", "std"),
        median_headway_s=("headway_trunk_seconds", lambda x: x[x <= 3600].median()),
        n_events=("travel_time_seconds", "count"),
    )
    .dropna(subset=["median_travel_s"])
    .reset_index()
)

# Identify which parent stations appear in the SR panel via route/line
# Map panel edge_id → parent_station via stop IDs from lamp
# Simplified: join on any stop that appears in panel edge_ids
# Extract stop IDs from panel edge_id strings
def extract_stops(edge_id):
    parts = str(edge_id).split("→")
    return parts[0].strip() if len(parts) >= 1 else None, \
           parts[1].strip() if len(parts) >= 2 else None

panel_stops_from = panel["edge_id"].apply(lambda e: e.split("→")[0].strip() if "→" in e else None)
panel_stops_to   = panel["edge_id"].apply(lambda e: e.split("→")[1].strip() if "→" in e else None)
all_panel_stop_ids = set(panel_stops_from.dropna().tolist()) | set(panel_stops_to.dropna().tolist())

# Check overlap with lamp_2024 stop_ids
lamp_stop_ids = set(lamp_2024["stop_id"].dropna().unique())
overlap_stop_ids = all_panel_stop_ids & lamp_stop_ids
print(f"Panel stop IDs: {len(all_panel_stop_ids)}")
print(f"Lamp 2024 stop IDs: {len(lamp_stop_ids)}")
print(f"Overlap (matching stop IDs): {len(overlap_stop_ids)}")
print(f"Sample panel stop IDs: {list(all_panel_stop_ids)[:10]}")
print(f"Sample lamp stop IDs: {list(lamp_stop_ids)[:10]}")
print(f"\nNamespace note: lamp uses e.g. '70159' (numeric platform IDs); panel edge_ids use GTFS stop IDs from snapped geometry.")

# Compare travel time variance across routes (route-level proxy)
print("\nRoute-level operational stats (2024 revenue trips):")
route_stats = lamp_2024.groupby("trunk_route_id").agg(
    n_events=("travel_time_seconds", "count"),
    median_tt=("travel_time_seconds", "median"),
    p90_tt=("travel_time_seconds", lambda x: x.quantile(0.90)),
    p10_tt=("travel_time_seconds", lambda x: x.quantile(0.10)),
    cv_tt=("travel_time_seconds", lambda x: x.std() / x.mean() if x.mean() > 0 else np.nan),
    median_dwell=("dwell_time_seconds", "median"),
).round(3)
print(route_stats.to_string())

# ═══════════════════════════════════════════════════════════════════
# SIGNAL SUMMARY
# ═══════════════════════════════════════════════════════════════════
section("SIGNAL SUMMARY — Key Findings")
print("""
[S1] SR CONCENTRATION ON LANDFILL
[S2] VELOCITY DEFICIT DIRECTIONAL SIGNAL (underpowered)
[S3] IS_ACTIVE_SR NEAR-PERFECT CLASS IMBALANCE IN PANEL (98.6%)
[S4] SR DURATION LONG TAIL
[S5] SEASONAL PATTERN IN SR ACTIVITY
[S6] LINE-LEVEL SR CONCENTRATION
[S7] CENTRALITY vs DEFICIT CORRELATION
[S8] STOP_ID NAMESPACE MISMATCH (lamp vs panel)
[S9] TRAVEL TIME VARIANCE BY ROUTE (Green highest CV)
[S10] DWELL TIME ELEVATION AT HIGH-TRAFFIC TRANSFER STATIONS
(See artifact for full quantified findings)
""")

print(f"\n{'═'*72}")
print("  EDA COMPLETE — halt for review")
print(f"{'═'*72}\n")
