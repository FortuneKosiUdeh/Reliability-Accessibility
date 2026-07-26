#!/usr/bin/env python3
"""
08-build-exploratory-panel.py
════════════════════════════════════════════════════════════════════════
Merges track segment geotechnical properties with weekly weather metrics
to create a continuous counterfactual baseline panel for 2024.

Steps:
  1. Load all 264 baseline network edges.
  2. Map geotechnical properties (substrate class) to edges.
  3. Load weekly weather data, filtered to 2024 (52 ISO weeks).
  4. Cross-join edges × weather weeks.
  5. Merge SR onset events (from sr_2024.csv) as the target variable.
  6. Assert no segments are dropped during joins.
  
Outputs:
  data/derived/exploratory_baseline_panel_2024.parquet
════════════════════════════════════════════════════════════════════════
"""
import logging
import sys
from pathlib import Path
import pandas as pd
import numpy as np

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data" / "derived"

EDGES_BASE = DERIVED / "edges_baseline.parquet"
WEATHER_PQ = DERIVED / "boston_weather_weekly.parquet"
CAUSAL_PQ = DERIVED / "causal_substrate_analytical_dataset.parquet"
SNAP_DIAG = DERIVED / "snap_diagnostic_report.csv"
SR_CSV = ROOT / "data" / "speed_restrictions" / "sr_2024.csv"
OUT_PQ = DERIVED / "exploratory_baseline_panel_2024.parquet"

SEP = "=" * 68

def assert_or_halt(condition: bool, msg: str) -> None:
    if not condition:
        log.error("RULE 3 HALT: %s", msg)
        sys.exit(1)

def main():
    log.info(SEP)
    log.info("BUILDING EXPLORATORY CONTINUOUS BASELINE PANEL (2024)")
    log.info(SEP)

    # 1. Load Baseline Edges
    edges = pd.read_parquet(EDGES_BASE)
    if "edge_id" not in edges.columns:
        if "from_stop_id" in edges.columns:
            edges["edge_id"] = edges["from_stop_id"].astype(str) + "→" + edges["to_stop_id"].astype(str)
        elif "from_stop" in edges.columns:
            edges["edge_id"] = edges["from_stop"].astype(str) + "→" + edges["to_stop"].astype(str)
            
    base_edges = edges[["edge_id", "route_id"]].drop_duplicates("edge_id")
    n_edges_start = len(base_edges)
    log.info(f"Loaded {n_edges_start} unique baseline network edges.")

    # 2. Map Geotechnical Properties
    snap = pd.read_csv(SNAP_DIAG)
    rid_col = next((c for c in ["restriction_id", "ID", "id"] if c in snap.columns), None)
    if "edge_id" not in snap.columns:
        snap["edge_id"] = snap["from_stop"].astype(str) + "→" + snap["to_stop"].astype(str)
    snap_edge = snap[[rid_col, "edge_id"]].rename(columns={rid_col: "ID"}).drop_duplicates("ID")
    
    causal = pd.read_parquet(CAUSAL_PQ)
    causal_id_col = next((c for c in ["restriction_id", "ID", "id"] if c in causal.columns), None)
    causal_sub = causal[[causal_id_col, "substrate_class", "dist_from_fill_m"]].rename(columns={causal_id_col: "ID"}).drop_duplicates()
    
    edge_substrate = snap_edge.merge(causal_sub, on="ID", how="inner")
    edge_substrate = edge_substrate.groupby("edge_id").first().reset_index().drop(columns=["ID"])
    
    # Merge onto base edges (left join to keep all edges)
    edges_geo = base_edges.merge(edge_substrate, on="edge_id", how="left")
    # Fill missing categorical as 'Unknown' so they aren't silently dropped in groupbys
    edges_geo["substrate_class"] = edges_geo["substrate_class"].fillna("Unknown")
    
    assert_or_halt(len(edges_geo) == n_edges_start, "Row count changed during geotechnical merge")
    assert_or_halt(edges_geo["edge_id"].nunique() == n_edges_start, "Unique edges lost during geotechnical merge")

    # 3. Load Weather Data (2024 Only)
    weather = pd.read_parquet(WEATHER_PQ)
    weather_2024 = weather[weather["iso_year"] == 2024].copy()
    n_weeks = weather_2024["iso_week"].nunique()
    log.info(f"Loaded {n_weeks} unique ISO weeks of weather data for 2024.")
    
    # 4. Cross-Join: Edges × Weeks
    edges_geo["key"] = 1
    weather_2024["key"] = 1
    panel = edges_geo.merge(weather_2024, on="key").drop(columns=["key"])
    
    # ── INLINE ASSERTION (Rule 3) ──────────────────────────────────────────────
    unique_edges_final = panel["edge_id"].nunique()
    assert_or_halt(unique_edges_final == n_edges_start, 
                   f"Dropped segments during merge! Expected {n_edges_start}, got {unique_edges_final}")
    
    expected_rows = n_edges_start * n_weeks
    assert_or_halt(len(panel) == expected_rows, 
                   f"Panel size mismatch! Expected {expected_rows}, got {len(panel)}")

    # 5. Merge SR Onset Target Variable
    sr = pd.read_csv(SR_CSV, parse_dates=["Date_Restriction_Reported"])
    # Get just the onsets
    sr_onsets = sr.groupby("ID").agg(start_date=("Date_Restriction_Reported", "min")).reset_index()
    sr_onsets["iso_year"] = sr_onsets["start_date"].dt.isocalendar().year.astype(int)
    sr_onsets["iso_week"] = sr_onsets["start_date"].dt.isocalendar().week.astype(int)
    
    sr_onsets_2024 = sr_onsets[sr_onsets["iso_year"] == 2024].copy()
    sr_mapped = sr_onsets_2024.merge(snap_edge, on="ID", how="inner")
    
    # Aggregate onsets to edge x week
    weekly_onsets = sr_mapped.groupby(["edge_id", "iso_year", "iso_week"]).size().reset_index(name="sr_onset_count")
    weekly_onsets["is_new_sr_onset"] = 1
    
    # Merge onto panel
    panel = panel.merge(weekly_onsets, on=["edge_id", "iso_year", "iso_week"], how="left")
    panel["sr_onset_count"] = panel["sr_onset_count"].fillna(0).astype(int)
    panel["is_new_sr_onset"] = panel["is_new_sr_onset"].fillna(0).astype(int)

    # 6. Save and Report
    panel.to_parquet(OUT_PQ, index=False)
    
    print("\n" + SEP)
    print("EXPLORATORY BASELINE PANEL (2024) - FINAL PROFILE")
    print(SEP)
    print(f"Final Dataset Shape: {panel.shape} (Rows, Columns)")
    print(f"Total Rows:          {len(panel):,}")
    print(f"Unique Segments:     {panel['edge_id'].nunique()}")
    print(f"Unique Weeks:        {panel['iso_week'].nunique()}")
    print("-" * 68)
    print("DISTRIBUTION OF TARGET VARIABLE (is_new_sr_onset):")
    print(panel["is_new_sr_onset"].value_counts().to_string())
    print(f"\nPositive Class Ratio: {panel['is_new_sr_onset'].mean():.4%}")
    print("-" * 68)
    print("ONSET COUNT DISTRIBUTION BY SUBSTRATE:")
    print(panel.groupby("substrate_class")["is_new_sr_onset"].sum().to_string())
    print(SEP)

if __name__ == "__main__":
    main()
