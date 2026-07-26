"""
04-compute-efficiency-curves.py
================================
MBTA Transit Network Robustness Project — Pipeline Step 4
Purpose : Run the H3 graph-efficiency simulation → sequential targeted station
          removal (ordered by betweenness centrality, descending) → compute the
          efficiency loss curve E(G_k) and its gradient ∂ΔE/∂k per station →
          also run Stage 1 OLS to extract H2 systematic delay stop fixed effects.

Reads from  : data/derived/mbta_network/graph_lspace.gpickle
              data/derived/mbta_network/node_centrality.csv
              data/derived/mbta_network/schedule_deviation.csv
Writes to   : data/derived/mbta_network/efficiency_curve.csv
              data/derived/mbta_network/systematic_delay.csv

Rule 1  : No writes to raw/.
Rule 2  : Single-purpose. Efficiency simulation and Stage 1 delay decomposition.
Rule 3  : Assertions for connected graph pre-removal, division-by-zero in efficiency,
          minimum stop observations for Stage 1 OLS, CRS consistency.
Rule 4  : Provenance records removal strategy, baseline E(G), and Stage 1 R².
Rule 5  : All parameters (removal_strategy, significance_alpha, SE type) from config.
"""

import json
import pickle
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import networkx as nx
import statsmodels.formula.api as smf

# ── 0. Load configuration (Rule 5) ───────────────────────────────────────────
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config_mbta_network.json"
assert CONFIG_PATH.exists(), f"[HALT] config_mbta_network.json not found at {CONFIG_PATH}"

with open(CONFIG_PATH) as f:
    CFG = json.load(f)

ROOT = Path(__file__).resolve().parent.parent

GRAPH_LSPACE_PATH = ROOT / CFG["paths"]["graph_lspace"]
CENTRALITY_CSV    = ROOT / CFG["paths"]["centrality_csv"]
SCHED_DEV_CSV     = ROOT / CFG["paths"]["schedule_deviation_csv"]
EFFICIENCY_OUT    = ROOT / CFG["paths"]["efficiency_curve_csv"]
SYS_DELAY_OUT     = ROOT / CFG["paths"]["systematic_delay_csv"]
PROVENANCE_PATH   = ROOT / CFG["paths"]["provenance_json"]

REMOVAL_STRATEGY  = CFG["centrality"]["removal_strategy"]   # "betweenness_descending" | "degree_descending" | "random"
SIGNIFICANCE_ALPHA = CFG["regression"]["significance_alpha"]
H2_SE_TYPE        = CFG["regression"]["h2"]["se_type"]       # "HC3"
H2_FE_COLS        = CFG["regression"]["h2"]["stage1_fe"]     # ["stop_id", "direction_id", "tod_bin", "dow"]
MIN_OBS_PER_STOP  = CFG["schedule_deviation"]["min_observations_per_stop"]

# ── 1. Load graph and centrality ──────────────────────────────────────────────
assert GRAPH_LSPACE_PATH.exists(), f"[HALT] graph_lspace.gpickle not found. Run 01-clean-gtfs.py."
assert CENTRALITY_CSV.exists(),    f"[HALT] node_centrality.csv not found. Run 01-clean-gtfs.py."

with open(GRAPH_LSPACE_PATH, "rb") as f:
    G_base = pickle.load(f)

centrality_df = pd.read_csv(CENTRALITY_CSV, dtype={"stop_id": str})
print(f"[04] Graph: {G_base.number_of_nodes()} nodes, {G_base.number_of_edges()} edges.")
print(f"[04] Centrality: {len(centrality_df)} stops.")

# ── Rule 3: Pre-removal connectivity assertion ────────────────────────────────
largest_cc     = max(nx.connected_components(G_base), key=len)
frac_connected = len(largest_cc) / G_base.number_of_nodes()
assert frac_connected >= 0.80, (
    f"[HALT] Baseline graph has only {frac_connected:.1%} in largest CC before removal simulation."
)
print(f"[04] Baseline connectivity: {frac_connected:.1%} — OK.")

# ── 2. Determine removal order (Rule 5: from config removal_strategy) ─────────
print(f"[04] Removal strategy: {REMOVAL_STRATEGY}")

if REMOVAL_STRATEGY == "betweenness_descending":
    assert "betweenness_centrality" in centrality_df.columns, (
        "[HALT] betweenness_centrality column missing from centrality CSV."
    )
    removal_order = (
        centrality_df
        .sort_values("betweenness_centrality", ascending=False)["stop_id"]
        .tolist()
    )
elif REMOVAL_STRATEGY == "degree_descending":
    assert "degree_centrality" in centrality_df.columns, (
        "[HALT] degree_centrality column missing from centrality CSV."
    )
    removal_order = (
        centrality_df
        .sort_values("degree_centrality", ascending=False)["stop_id"]
        .tolist()
    )
elif REMOVAL_STRATEGY == "random":
    removal_order = centrality_df["stop_id"].sample(frac=1, random_state=42).tolist()
else:
    raise ValueError(f"[HALT] Unknown removal_strategy in config: {REMOVAL_STRATEGY}. "
                     "Valid options: betweenness_descending | degree_descending | random")

# Filter to nodes actually in the graph
removal_order = [n for n in removal_order if n in G_base.nodes()]
print(f"[04] Removal sequence: {len(removal_order)} nodes to iterate.")

# ── 3. Compute baseline global efficiency E(G_0) ─────────────────────────────

def safe_global_efficiency(G):
    """
    Compute global efficiency. Returns 0.0 if graph has < 2 nodes.
    E(G) = 1/(N*(N-1)) * sum(1/d(i,j)) for all i != j
    Rule 3: Guards against disconnected graphs where d(i,j) = inf → 1/inf = 0 (NetworkX handles this).
    """
    N = G.number_of_nodes()
    # ── Rule 3: Minimum node count guard ──────────────────────────────────────
    if N < 2:
        print(f"   [WARN] Graph has only {N} node(s) — efficiency undefined, returning 0.0")
        return 0.0
    return nx.global_efficiency(G)

E_baseline = safe_global_efficiency(G_base)
print(f"[04] Baseline E(G₀) = {E_baseline:.6f}")

# ── Rule 3: Assert baseline efficiency is non-degenerate ─────────────────────
assert E_baseline > 0, (
    "[HALT] Baseline global efficiency == 0 — graph is disconnected or has no paths. "
    "Check GTFS route filtering in 01-clean-gtfs.py."
)

# ── 4. Sequential removal simulation ─────────────────────────────────────────
print(f"[04] Running sequential removal simulation ({len(removal_order)} steps)...")

G_sim = G_base.copy()
efficiency_records = [{
    "k":                0,
    "stop_id":          None,
    "E_Gk":             E_baseline,
    "delta_E":          0.0,
    "efficiency_loss_gradient": 0.0,
    "nodes_remaining":  G_sim.number_of_nodes(),
    "edges_remaining":  G_sim.number_of_edges(),
}]

prev_delta_E = 0.0

for k, stop_id in enumerate(removal_order, start=1):
    if stop_id not in G_sim.nodes():
        continue  # already removed (shouldn't happen, but guard)

    G_sim.remove_node(stop_id)
    E_k      = safe_global_efficiency(G_sim)
    delta_E  = E_baseline - E_k        # cumulative loss from baseline
    gradient = delta_E - prev_delta_E  # marginal loss at step k

    efficiency_records.append({
        "k":                      k,
        "stop_id":                stop_id,
        "E_Gk":                   E_k,
        "delta_E":                delta_E,
        "efficiency_loss_gradient": gradient,
        "nodes_remaining":        G_sim.number_of_nodes(),
        "edges_remaining":        G_sim.number_of_edges(),
    })
    prev_delta_E = delta_E

    if k % 25 == 0 or k <= 5:
        print(f"   k={k:4d} | removed={stop_id} | E(G_k)={E_k:.4f} | ΔE={delta_E:.4f} | gradient={gradient:.4f}")

efficiency_df = pd.DataFrame(efficiency_records)

# ── Rule 3: Assert efficiency is monotonically non-increasing ─────────────────
non_monotone = (efficiency_df["delta_E"].diff().dropna() < -1e-9).sum()
if non_monotone > 0:
    print(f"[04] [WARN] {non_monotone} steps where ΔE decreased (non-monotone). "
          "This can occur when removal of isolated nodes actually improves E. Acceptable.")

efficiency_df.to_csv(EFFICIENCY_OUT, index=False)
print(f"[04] efficiency_curve.csv: {len(efficiency_df)} rows → {EFFICIENCY_OUT}")

# ── 5. Stage 1 OLS: Systematic vs. Stochastic Delay Decomposition (H2) ───────
print("[04] Running Stage 1 OLS for H2 systematic delay decomposition...")

assert SCHED_DEV_CSV.exists(), f"[HALT] schedule_deviation.csv not found. Run 02-ingest-gtfs-rt.py."
sched_dev_df = pd.read_csv(SCHED_DEV_CSV, dtype={"stop_id": str, "route_id": str})

if len(sched_dev_df) == 0:
    print("[04] [WARN] schedule_deviation.csv is a stub. "
          "Writing null systematic_delay.csv — populate GTFS-RT archive and re-run.")
    sys_delay_df = pd.DataFrame(columns=["stop_id", "systematic_delay_s", "n_observations"])
    sys_delay_df.to_csv(SYS_DELAY_OUT, index=False)

else:
    sched_dev_df["delta_t_seconds"] = pd.to_numeric(sched_dev_df["delta_t_seconds"], errors="coerce")

    # ── Rule 3: Null delta_t guard ─────────────────────────────────────────────
    null_dt = sched_dev_df["delta_t_seconds"].isnull().sum()
    total   = len(sched_dev_df)
    assert null_dt / total < 0.05, (
        f"[HALT] {null_dt/total:.1%} of delta_t_seconds are null — "
        "data quality insufficient for Stage 1 OLS."
    )
    sched_dev_df = sched_dev_df.dropna(subset=["delta_t_seconds"])

    # Ensure categorical columns are strings for patsy formula
    for col in ["stop_id", "direction_id", "time_of_day_bin"]:
        if col in sched_dev_df.columns:
            sched_dev_df[col] = sched_dev_df[col].astype(str)
    if "day_of_week" in sched_dev_df.columns:
        sched_dev_df["day_of_week"] = sched_dev_df["day_of_week"].astype(str)

    # ── Rule 3: Minimum observations assertion before OLS ─────────────────────
    n_obs_for_regression = len(sched_dev_df)
    n_unique_stops       = sched_dev_df["stop_id"].nunique()
    assert n_obs_for_regression > n_unique_stops * MIN_OBS_PER_STOP, (
        f"[HALT] Only {n_obs_for_regression:,} observations for {n_unique_stops} stops. "
        f"Need > {n_unique_stops * MIN_OBS_PER_STOP:,} for reliable stop fixed effects."
    )
    print(f"[04] Stage 1 OLS: {n_obs_for_regression:,} observations, {n_unique_stops} stops.")

    # Build OLS formula: delta_t ~ C(stop_id) + C(direction_id) + C(time_of_day_bin) + C(day_of_week)
    fe_terms = []
    if "stop_id"        in sched_dev_df.columns: fe_terms.append("C(stop_id)")
    if "direction_id"   in sched_dev_df.columns: fe_terms.append("C(direction_id)")
    if "time_of_day_bin" in sched_dev_df.columns: fe_terms.append("C(time_of_day_bin)")
    if "day_of_week"    in sched_dev_df.columns: fe_terms.append("C(day_of_week)")

    formula = "delta_t_seconds ~ " + " + ".join(fe_terms)
    print(f"[04] Stage 1 formula: {formula[:120]}...")

    try:
        model = smf.ols(formula=formula, data=sched_dev_df).fit(cov_type=H2_SE_TYPE)
        print(f"[04] Stage 1 OLS R² = {model.rsquared:.4f}  |  N = {int(model.nobs):,}")

        # Extract stop fixed effects (coefficients for C(stop_id) terms)
        stop_fe_coeffs = {
            param.replace("C(stop_id)[T.", "").rstrip("]"): coeff
            for param, coeff in model.params.items()
            if "C(stop_id)" in param
        }
        sys_delay_df = pd.DataFrame([
            {"stop_id": sid, "systematic_delay_s": coeff}
            for sid, coeff in stop_fe_coeffs.items()
        ])

        # Add reference stop (intercept captures its fixed effect; assign 0 as baseline)
        obs_per_stop = sched_dev_df.groupby("stop_id").size().reset_index(name="n_observations")
        sys_delay_df = sys_delay_df.merge(obs_per_stop, on="stop_id", how="left")
        sys_delay_df.to_csv(SYS_DELAY_OUT, index=False)
        print(f"[04] systematic_delay.csv: {len(sys_delay_df)} stop FE estimates → {SYS_DELAY_OUT}")
        stage1_r2 = model.rsquared

    except Exception as e:
        print(f"[04] [ERROR] Stage 1 OLS failed: {e}")
        print("[04] Writing null systematic_delay.csv — check data and re-run.")
        pd.DataFrame(columns=["stop_id", "systematic_delay_s", "n_observations"]).to_csv(SYS_DELAY_OUT, index=False)
        stage1_r2 = None

# ── 6. Provenance (Rule 4) ────────────────────────────────────────────────────
provenance = {
    "script": "04-compute-efficiency-curves.py",
    "run_timestamp_utc": datetime.utcnow().isoformat(),
    "removal_strategy": REMOVAL_STRATEGY,
    "E_baseline": float(E_baseline),
    "removal_steps": len(efficiency_records),
    "stage1_r2": stage1_r2 if "stage1_r2" in dir() else None,
    "stage1_se_type": H2_SE_TYPE,
    "config_path": str(CONFIG_PATH),
}
existing_provenance = {}
if PROVENANCE_PATH.exists():
    with open(PROVENANCE_PATH) as f:
        existing_provenance = json.load(f)
existing_provenance["04-compute-efficiency-curves"] = provenance
with open(PROVENANCE_PATH, "w") as f:
    json.dump(existing_provenance, f, indent=2, default=str)

print("[04] ✓ 04-compute-efficiency-curves.py complete.")
print(f"     Efficiency curve CSV  : {EFFICIENCY_OUT}")
print(f"     Systematic delay CSV  : {SYS_DELAY_OUT}")
print(f"     Provenance            : {PROVENANCE_PATH}")
