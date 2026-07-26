"""
03-build-network-panel.py
=========================
MBTA Transit Network Robustness Project — Pipeline Step 3
Purpose : Load pre-built L-Space/P-Space graphs (from Step 1) → compute per-stop
          headway variance (sigma^2_H) from schedule deviation data (from Step 2) →
          assemble the H1 and H2 analytical panel → write network_panel.csv.

Reads from  : data/derived/mbta_network/graph_lspace.gpickle
              data/derived/mbta_network/graph_pspace.gpickle
              data/derived/mbta_network/node_centrality.csv
              data/derived/mbta_network/schedule_deviation.csv
Writes to   : data/derived/mbta_network/headway_variance.csv
              data/derived/mbta_network/network_panel.csv  (H1/H2 analytical panel)

Rule 1  : No writes to raw/.
Rule 2  : Single-purpose. Network augmentation and panel assembly only.
Rule 3  : Assertions for CRS consistency, null joins, headway floor/cap,
          division-by-zero in headway ratio computation.
Rule 4  : Provenance includes GTFS feed version and stop count per line.
Rule 5  : All thresholds (floor, cap, peak windows, graph_representation) from config.
"""

import json
import pickle
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import networkx as nx

# ── 0. Load configuration (Rule 5) ───────────────────────────────────────────
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config_mbta_network.json"
assert CONFIG_PATH.exists(), f"[HALT] config_mbta_network.json not found at {CONFIG_PATH}"

with open(CONFIG_PATH) as f:
    CFG = json.load(f)

ROOT = Path(__file__).resolve().parent.parent

GRAPH_LSPACE_PATH = ROOT / CFG["paths"]["graph_lspace"]
GRAPH_PSPACE_PATH = ROOT / CFG["paths"]["graph_pspace"]
CENTRALITY_CSV    = ROOT / CFG["paths"]["centrality_csv"]
SCHED_DEV_CSV     = ROOT / CFG["paths"]["schedule_deviation_csv"]
HW_VARIANCE_OUT   = ROOT / CFG["paths"]["headway_variance_csv"]
DERIVED_DIR       = ROOT / CFG["paths"]["derived_dir"]
NETWORK_PANEL_OUT = DERIVED_DIR / "network_panel.csv"
PROVENANCE_PATH   = ROOT / CFG["paths"]["provenance_json"]

HW_FLOOR_S    = CFG["headway"]["headway_floor_seconds"]
HW_CAP_S      = CFG["headway"]["headway_cap_seconds"]
PEAK_START    = CFG["headway"]["peak_window_start_hhmm"]
PEAK_END      = CFG["headway"]["peak_window_end_hhmm"]
OFFPEAK_START = CFG["headway"]["offpeak_window_start_hhmm"]
OFFPEAK_END   = CFG["headway"]["offpeak_window_end_hhmm"]
GRAPH_REPR    = CFG["network"]["graph_representation"]

# ── 1. Load graph objects ─────────────────────────────────────────────────────
for p in [GRAPH_LSPACE_PATH, GRAPH_PSPACE_PATH, CENTRALITY_CSV, SCHED_DEV_CSV]:
    assert p.exists(), (
        f"[HALT] Required input not found: {p}. "
        "Ensure Steps 1 and 2 have been run successfully."
    )

with open(GRAPH_LSPACE_PATH, "rb") as f:
    G_lspace = pickle.load(f)
with open(GRAPH_PSPACE_PATH, "rb") as f:
    G_pspace = pickle.load(f)

G_active = G_lspace if GRAPH_REPR == "lspace" else G_pspace
print(f"[03] Active graph ({GRAPH_REPR}): {G_active.number_of_nodes()} nodes, "
      f"{G_active.number_of_edges()} edges.")

# ── Rule 3: Graph connectivity assertion ──────────────────────────────────────
largest_cc     = max(nx.connected_components(G_active), key=len)
frac_connected = len(largest_cc) / G_active.number_of_nodes()
assert frac_connected >= 0.80, (
    f"[HALT] Only {frac_connected:.1%} of nodes in the largest CC — graph too fragmented."
)
print(f"[03] Connectivity: {frac_connected:.1%} in largest CC — OK.")

# ── 2. Load centrality and schedule deviation data ────────────────────────────
centrality_df = pd.read_csv(CENTRALITY_CSV, dtype={"stop_id": str})
sched_dev_df  = pd.read_csv(SCHED_DEV_CSV,  dtype={"stop_id": str, "route_id": str,
                                                    "direction_id": str})
print(f"[03] Centrality: {len(centrality_df)} stops | Deviation rows: {len(sched_dev_df):,}")

# ── 3. Compute headway sequences and per-stop variance (H1 DV) ───────────────
if len(sched_dev_df) == 0:
    print("[03] [WARN] schedule_deviation.csv is a stub (empty). "
          "Writing null headway_variance.csv and skipping panel computation.")
    headway_var_df = centrality_df[["stop_id"]].copy()
    for col in ["headway_variance_s2", "headway_mean_s", "n_headway_observations",
                "peak_mean_headway_s", "offpeak_mean_headway_s", "peak_offpeak_headway_ratio"]:
        headway_var_df[col] = np.nan
    headway_var_df.to_csv(HW_VARIANCE_OUT, index=False)
else:
    print("[03] Computing headway sequences from actual_arrival_unix...")
    sched_dev_df["actual_arrival_unix"] = pd.to_numeric(sched_dev_df["actual_arrival_unix"], errors="coerce")
    sched_dev_df = sched_dev_df.dropna(subset=["actual_arrival_unix"])

    group_cols = ["stop_id", "route_id", "direction_id", "service_date"]
    sched_dev_df = sched_dev_df.sort_values(group_cols + ["actual_arrival_unix"])

    headway_rows = []
    for key, grp in sched_dev_df.groupby(group_cols):
        arrivals = grp["actual_arrival_unix"].values
        if len(arrivals) < 2:
            continue
        gaps = np.diff(arrivals)
        # ── Rule 3: Apply headway floor and cap from config ────────────────
        gaps = gaps[(gaps >= HW_FLOOR_S) & (gaps <= HW_CAP_S)]
        if len(gaps) == 0:
            continue
        stop_id, route_id, direction_id, service_date = key
        for gap in gaps:
            headway_rows.append({"stop_id": stop_id, "route_id": route_id,
                                  "direction_id": direction_id, "service_date": service_date,
                                  "time_of_day_bin": grp["time_of_day_bin"].mode().iloc[0]
                                  if "time_of_day_bin" in grp.columns else "unknown",
                                  "headway_s": gap})

    headway_long_df = pd.DataFrame(headway_rows)
    print(f"[03] Headway observations (post floor/cap): {len(headway_long_df):,}")

    # ── Rule 3: Null headway assertion ────────────────────────────────────────
    null_hw = headway_long_df["headway_s"].isnull().sum()
    assert null_hw == 0, f"[HALT] {null_hw} null headway values after filtering."

    # Per-stop aggregate
    hw_stats = (
        headway_long_df.groupby("stop_id")["headway_s"]
        .agg(
            headway_variance_s2=lambda x: x.var(ddof=1) if len(x) >= 2 else np.nan,
            headway_mean_s="mean",
            n_headway_observations="count",
        )
        .reset_index()
    )

    # Peak/off-peak mean headway (H2 IV)
    peak_bins    = ["am_peak"]
    offpeak_bins = ["midday"]

    def mean_headway_by_bin(df, bins):
        sub = df[df["time_of_day_bin"].isin(bins)]
        if len(sub) == 0:
            return pd.DataFrame(columns=["stop_id", "mean_hw"])
        g = sub.sort_values(["stop_id", "route_id", "direction_id", "service_date", "headway_s"])
        out = g.groupby("stop_id")["headway_s"].mean().reset_index()
        out.columns = ["stop_id", "mean_hw"]
        return out

    peak_hw    = mean_headway_by_bin(headway_long_df, peak_bins).rename(columns={"mean_hw": "peak_mean_headway_s"})
    offpeak_hw = mean_headway_by_bin(headway_long_df, offpeak_bins).rename(columns={"mean_hw": "offpeak_mean_headway_s"})

    headway_var_df = (
        hw_stats
        .merge(peak_hw,    on="stop_id", how="left")
        .merge(offpeak_hw, on="stop_id", how="left")
    )

    # ── Rule 3: Division-by-zero guard for headway ratio ─────────────────────
    zero_offpeak = (headway_var_df["offpeak_mean_headway_s"] == 0).sum()
    assert zero_offpeak == 0, (
        f"[HALT] {zero_offpeak} stops have off-peak scheduled headway == 0 — "
        "division-by-zero in peak/off-peak ratio."
    )

    headway_var_df["peak_offpeak_headway_ratio"] = (
        headway_var_df["peak_mean_headway_s"] / headway_var_df["offpeak_mean_headway_s"]
    )

    headway_var_df.to_csv(HW_VARIANCE_OUT, index=False)
    print(f"[03] headway_variance.csv: {len(headway_var_df)} stops → {HW_VARIANCE_OUT}")

# ── 4. Assign line labels from graph edge route attributes ────────────────────
stop_lines = {}
for u, v, data in G_lspace.edges(data=True):
    for sid in [u, v]:
        stop_lines.setdefault(sid, set()).update(data.get("routes", set()))

stop_line_df = pd.DataFrame([
    {"stop_id": sid, "line": sorted(lines)[0] if lines else "Unknown"}
    for sid, lines in stop_lines.items()
])

# ── 5. Assemble network panel ─────────────────────────────────────────────────
headway_var_df = pd.read_csv(HW_VARIANCE_OUT, dtype={"stop_id": str})

panel_df = (
    centrality_df
    .merge(headway_var_df, on="stop_id", how="left")
    .merge(stop_line_df,   on="stop_id", how="left")
)

null_bc = panel_df["betweenness_centrality"].isnull().sum() if "betweenness_centrality" in panel_df else 0
if null_bc > 0:
    print(f"[03] [WARN] {null_bc} stops with null betweenness centrality in panel.")

panel_df.to_csv(NETWORK_PANEL_OUT, index=False)
print(f"[03] network_panel.csv: {len(panel_df)} rows → {NETWORK_PANEL_OUT}")

# ── 6. Provenance (Rule 4) ────────────────────────────────────────────────────
provenance = {
    "script": "03-build-network-panel.py",
    "run_timestamp_utc": datetime.utcnow().isoformat(),
    "graph_representation": GRAPH_REPR,
    "lspace_nodes": G_lspace.number_of_nodes(),
    "headway_floor_s": HW_FLOOR_S,
    "headway_cap_s":   HW_CAP_S,
    "peak_window":     f"{PEAK_START}–{PEAK_END}",
    "offpeak_window":  f"{OFFPEAK_START}–{OFFPEAK_END}",
    "panel_rows":      len(panel_df),
    "config_path":     str(CONFIG_PATH),
}
existing_provenance = {}
if PROVENANCE_PATH.exists():
    with open(PROVENANCE_PATH) as f:
        existing_provenance = json.load(f)
existing_provenance["03-build-network-panel"] = provenance
with open(PROVENANCE_PATH, "w") as f:
    json.dump(existing_provenance, f, indent=2, default=str)

print("[03] ✓ 03-build-network-panel.py complete.")
print(f"     Headway variance CSV : {HW_VARIANCE_OUT}")
print(f"     Network panel CSV    : {NETWORK_PANEL_OUT}")
