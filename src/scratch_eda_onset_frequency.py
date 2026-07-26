import pandas as pd
import numpy as np
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data" / "derived"
SR_CSV = ROOT / "data" / "speed_restrictions" / "sr_2024.csv"
SNAP_DIAG = DERIVED / "snap_diagnostic_report.csv"
CAUSAL_PARQUET = DERIVED / "causal_substrate_analytical_dataset.parquet"
EDGES_BASE = DERIVED / "edges_baseline.parquet"

print("="*60)
print("EXPLORATORY EDA: SUBSTRATE VS SR ONSET FREQUENCY")
print("="*60)

# 1. Load SR Data
sr = pd.read_csv(SR_CSV, parse_dates=["Date_Restriction_Reported", "Calendar_Date"])
# We want unique SR events (new onsets). 
# Group by ID and get the first reported date.
sr_events = sr.groupby("ID").agg(
    start_date=("Date_Restriction_Reported", "min"),
    line=("Line", "first")
).reset_index()
print(f"Total unique SR events in 2024: {len(sr_events)}")

# 2. Map SRs to Edges
snap = pd.read_csv(SNAP_DIAG)
rid_col = next((c for c in ["restriction_id", "ID", "id"] if c in snap.columns), None)
if "edge_id" not in snap.columns:
    snap["edge_id"] = snap["from_stop"].astype(str) + "→" + snap["to_stop"].astype(str)
snap_edge = snap[[rid_col, "edge_id"]].rename(columns={rid_col: "ID"}).drop_duplicates("ID")

sr_mapped = sr_events.merge(snap_edge, on="ID", how="inner")
print(f"SR events mapped to specific edges: {len(sr_mapped)}")

# 3. Get Substrate per Edge
# The causal dataset has restriction_id -> substrate. We can use it to infer edge substrate.
causal = pd.read_parquet(CAUSAL_PARQUET)
causal_id_col = next((c for c in ["restriction_id", "ID", "id"] if c in causal.columns), None)
causal_sub = causal[[causal_id_col, "substrate_class"]].rename(columns={causal_id_col: "ID"}).drop_duplicates()

# Map causal substrate to edge via the SRs in the causal dataset
edge_substrate = snap_edge.merge(causal_sub, on="ID", how="inner")
edge_substrate = edge_substrate.groupby("edge_id")["substrate_class"].first().reset_index()

# What about edges with NO SRs? We should load edges_baseline
edges = pd.read_parquet(EDGES_BASE)
if "edge_id" not in edges.columns:
    if "from_stop_id" in edges.columns:
        edges["edge_id"] = edges["from_stop_id"].astype(str) + "→" + edges["to_stop_id"].astype(str)
    elif "from_stop" in edges.columns:
        edges["edge_id"] = edges["from_stop"].astype(str) + "→" + edges["to_stop"].astype(str)
all_edges = edges[["edge_id", "route_id"]].drop_duplicates("edge_id")

# Merge substrate onto all edges (left join). Edges without substrate in causal will be NaN for now.
# Note: For a true baseline, we'd spatially join all edges to the geology shapefile. 
# Here, we use the known substrate for edges that had at least one SR.
edge_panel = all_edges.merge(edge_substrate, on="edge_id", how="left")
print(f"Total network edges: {len(edge_panel)}")
print(f"Edges with known substrate (from causal set): {edge_panel['substrate_class'].notna().sum()}")

# 4. Count SR Onsets per Edge
onset_counts = sr_mapped.groupby("edge_id").size().reset_index(name="onset_count")
edge_panel = edge_panel.merge(onset_counts, on="edge_id", how="left")
edge_panel["onset_count"] = edge_panel["onset_count"].fillna(0).astype(int)

print("\n--- SR Onset Frequency by Substrate (Edges with known substrate) ---")
valid_edges = edge_panel[edge_panel["substrate_class"].notna()].copy()
stats = valid_edges.groupby("substrate_class")["onset_count"].agg(["count", "mean", "median", "max", "sum"])
print(stats.round(2).to_string())

print("\n--- Edges with Multiple SRs (Chronic Hotspots) ---")
valid_edges["is_chronic"] = valid_edges["onset_count"] >= 2
chronic_stats = valid_edges.groupby("substrate_class")["is_chronic"].mean() * 100
print("Percentage of edges experiencing >= 2 SRs:")
print(chronic_stats.round(1).astype(str) + "%")

print("\n--- Temporal Distribution of Onsets (by Month) ---")
sr_mapped_sub = sr_mapped.merge(edge_substrate, on="edge_id", how="inner")
sr_mapped_sub["month"] = sr_mapped_sub["start_date"].dt.month
monthly_counts = sr_mapped_sub.groupby(["month", "substrate_class"]).size().unstack(fill_value=0)
print(monthly_counts.to_string())

print("\n--- Top 10 High-Frequency Edges ---")
top_edges = edge_panel.sort_values("onset_count", ascending=False).head(10)
print(top_edges[["edge_id", "route_id", "substrate_class", "onset_count"]].to_string(index=False))
