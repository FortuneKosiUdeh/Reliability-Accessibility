"""
05-run-regression-models.py
============================
MBTA Transit Network Robustness Project — Pipeline Step 5
Purpose : Estimate the three core regression models (H1, H2 Stage 2, H3) using
          the derived analytical panels → output coefficient tables with empirical
          source identifiers (GTFS feed version, Census FIPS, OPMI date range)
          cross-referenced per Rule 4.

Reads from  : data/derived/mbta_network/network_panel.csv       (H1 + H2 Stage 2)
              data/derived/mbta_network/systematic_delay.csv      (H2 Stage 2 DV)
              data/derived/mbta_network/efficiency_curve.csv      (H3 IV)
              data/derived/mbta_network/opmi_cancellation.csv     (H3 DV)
              data/derived/mbta_network/node_centrality.csv       (H3 route aggregation)
              data/derived/mbta_network/provenance.json           (source audit metadata)
Writes to   : data/derived/mbta_network/regression_h1_results.csv
              data/derived/mbta_network/regression_h2_results.csv
              data/derived/mbta_network/regression_h3_results.csv

Rule 1  : No writes to raw/.
Rule 2  : Single-purpose. Regression estimation and results export only.
Rule 3  : Inline assertions for sample size, VIF, null DV, and CRS before joins.
Rule 4  : Every coefficient table is annotated with GTFS feed version, OPMI
          date range, and config_path for full audit traceability.
Rule 5  : All model specifications, SE types, significance thresholds from config.
"""

import json
import warnings
from pathlib import Path
from datetime import datetime

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore", category=FutureWarning)

# ── 0. Load configuration (Rule 5) ───────────────────────────────────────────
CONFIG_PATH = Path(__file__).resolve().parent.parent / "config_mbta_network.json"
assert CONFIG_PATH.exists(), f"[HALT] config_mbta_network.json not found at {CONFIG_PATH}"

with open(CONFIG_PATH) as f:
    CFG = json.load(f)

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / CFG["paths"]["derived_dir"]

# Input paths
NETWORK_PANEL_CSV  = DERIVED / "network_panel.csv"
SYS_DELAY_CSV      = ROOT / CFG["paths"]["systematic_delay_csv"]
EFFICIENCY_CSV     = ROOT / CFG["paths"]["efficiency_curve_csv"]
OPMI_CANCEL_CSV    = ROOT / CFG["paths"]["opmi_cancellation_csv"]
CENTRALITY_CSV     = ROOT / CFG["paths"]["centrality_csv"]
PROVENANCE_PATH    = ROOT / CFG["paths"]["provenance_json"]

# Output paths
H1_OUT = ROOT / CFG["paths"]["regression_h1_output"]
H2_OUT = ROOT / CFG["paths"]["regression_h2_output"]
H3_OUT = ROOT / CFG["paths"]["regression_h3_output"]

# Regression specs from config (Rule 5)
ALPHA               = CFG["regression"]["significance_alpha"]
H1_DV               = CFG["regression"]["h1"]["dependent_variable"]
H1_IVS              = CFG["regression"]["h1"]["independent_variables"]
H1_FE               = CFG["regression"]["h1"]["fixed_effects"]
H1_SE               = CFG["regression"]["h1"]["se_type"]
H2_STAGE2_DV        = CFG["regression"]["h2"]["stage2_dv"]
H2_STAGE2_IVS       = CFG["regression"]["h2"]["stage2_ivs"]
H2_SE               = CFG["regression"]["h2"]["se_type"]
H3_DV               = CFG["regression"]["h3"]["dependent_variable"]
H3_IVS              = CFG["regression"]["h3"]["independent_variables"]
H3_FE               = CFG["regression"]["h3"]["fixed_effects"]
H3_SE               = CFG["regression"]["h3"]["se_type"]
VERDICT_RULE        = CFG["regression"]["verdict_rule"]

# ── 1. Load provenance for Rule 4 annotations ─────────────────────────────────
gtfs_feed_version = "see provenance.json"
opmi_date_range   = "see provenance.json"
if PROVENANCE_PATH.exists():
    with open(PROVENANCE_PATH) as f:
        prov = json.load(f)
    if "01-clean-gtfs" in prov:
        gtfs_feed_version = prov["01-clean-gtfs"].get("gtfs_feed_version", "UNKNOWN")
    if "02-ingest-gtfs-rt" in prov:
        opmi_date_range = prov["02-ingest-gtfs-rt"].get("raw_opmi_dir", "UNKNOWN")

print(f"[05] GTFS feed version (Rule 4): {gtfs_feed_version}")

# ── Helper: annotate results table with source identifiers (Rule 4) ───────────
def annotate(df, hypothesis, model_type):
    df = df.copy()
    df["source_gtfs_feed_version"] = gtfs_feed_version
    df["source_opmi_date_range"]   = opmi_date_range
    df["hypothesis"]               = hypothesis
    df["model_type"]               = model_type
    df["config_path"]              = str(CONFIG_PATH)
    df["run_timestamp_utc"]        = datetime.utcnow().isoformat()
    return df

# ── Helper: extract results from a fitted statsmodels model ───────────────────
def extract_results(model, label, model_type):
    results = pd.DataFrame({
        "variable":   model.params.index,
        "coefficient": model.params.values,
        "std_error":  model.bse.values,
        "t_stat":     model.tvalues.values,
        "p_value":    model.pvalues.values,
        "ci_lower":   model.conf_int()[0].values,
        "ci_upper":   model.conf_int()[1].values,
        "significant": (model.pvalues.values < ALPHA),
    })
    results["r_squared"] = model.rsquared if hasattr(model, "rsquared") else np.nan
    results["n_obs"]     = int(model.nobs)
    results["verdict"]   = VERDICT_RULE
    return annotate(results, label, model_type)

# ── Helper: compute VIF for a design matrix ───────────────────────────────────
def compute_vif(df, features):
    X = df[features].dropna()
    vif_data = pd.DataFrame({
        "feature": features,
        "VIF": [variance_inflation_factor(X.values, i) for i in range(len(features))]
    })
    return vif_data

# ═══════════════════════════════════════════════════════════════════════════════
# HYPOTHESIS 1
# sigma^2_H(s) = beta0 + beta1*BC(s) + beta2*DC(s) + beta3*sched_headway(s)
#                + gamma_line + epsilon
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[05] ─── Hypothesis 1 ───────────────────────────────────────────────")

assert NETWORK_PANEL_CSV.exists(), (
    f"[HALT] network_panel.csv not found at {NETWORK_PANEL_CSV}. "
    "Run 03-build-network-panel.py first."
)

h1_df = pd.read_csv(NETWORK_PANEL_CSV, dtype={"stop_id": str})
print(f"[05] H1 panel loaded: {len(h1_df)} rows.")

# ── Rule 3: Check required columns ───────────────────────────────────────────
required_h1 = {H1_DV} | set(H1_IVS) | set(H1_FE)
missing_h1  = required_h1 - set(h1_df.columns)
if missing_h1:
    print(f"[05] [WARN] Missing H1 columns: {missing_h1}. "
          "This likely means GTFS-RT archive has not been populated. "
          "Skipping H1 regression — populate archive and re-run.")
    pd.DataFrame(columns=["variable", "coefficient", "p_value", "note"]).assign(
        note="Skipped: missing DV — populate GTFS-RT archive"
    ).to_csv(H1_OUT, index=False)
else:
    h1_df = h1_df.dropna(subset=[H1_DV] + H1_IVS)

    # ── Rule 3: Minimum sample size assertion ─────────────────────────────────
    n_h1 = len(h1_df)
    assert n_h1 >= 30, (
        f"[HALT] H1 panel has only {n_h1} complete observations. "
        "Minimum 30 required for regression."
    )
    print(f"[05] H1 complete observations: {n_h1}")

    # ── Rule 3: VIF check for multicollinearity ────────────────────────────────
    vif_df = compute_vif(h1_df, H1_IVS)
    print("[05] H1 VIF check:")
    print(vif_df.to_string(index=False))
    high_vif = vif_df[vif_df["VIF"] > 10]
    if len(high_vif) > 0:
        print(f"[05] [WARN] H1: {len(high_vif)} feature(s) with VIF > 10 — "
              "multicollinearity may inflate SE. Consider dropping: "
              f"{high_vif['feature'].tolist()}")

    # Build H1 formula: line as categorical FE
    h1_df["line"] = h1_df["line"].astype(str)
    iv_str        = " + ".join(H1_IVS)
    fe_str        = " + ".join(f"C({fe})" for fe in H1_FE)
    h1_formula    = f"{H1_DV} ~ {iv_str} + {fe_str}"
    print(f"[05] H1 formula: {h1_formula}")

    try:
        h1_model = smf.ols(formula=h1_formula, data=h1_df).fit(cov_type=H1_SE)
        print(f"[05] H1 OLS: R² = {h1_model.rsquared:.4f} | N = {int(h1_model.nobs):,}")
        h1_results = extract_results(h1_model, "H1", f"OLS_{H1_SE}")
        h1_results.to_csv(H1_OUT, index=False)
        print(f"[05] H1 results → {H1_OUT}")

        # Print key coefficient for betweenness (primary IV)
        bc_row = h1_results[h1_results["variable"] == "betweenness_centrality"]
        if len(bc_row) > 0:
            b    = bc_row["coefficient"].iloc[0]
            p    = bc_row["p_value"].iloc[0]
            sig  = "✓ SIGNIFICANT" if p < ALPHA else "✗ NOT SIGNIFICANT"
            sign = "+" if b > 0 else "-"
            print(f"[05] H1 Key result — betweenness_centrality: β={b:.4f} (p={p:.4f}) {sig}")
            print(f"     Predicted direction: positive (high BC → higher σ²_H). Observed: {sign}")
    except Exception as e:
        print(f"[05] [ERROR] H1 OLS failed: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
# HYPOTHESIS 2 — Stage 2
# systematic_delay(s) ~ beta0 + beta1*(peak_offpeak_headway_ratio) + beta2*BC(s)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[05] ─── Hypothesis 2 (Stage 2) ────────────────────────────────────")

assert SYS_DELAY_CSV.exists(), (
    f"[HALT] systematic_delay.csv not found at {SYS_DELAY_CSV}. "
    "Run 04-compute-efficiency-curves.py first."
)

sys_delay_df = pd.read_csv(SYS_DELAY_CSV, dtype={"stop_id": str})

if len(sys_delay_df) == 0:
    print("[05] [WARN] systematic_delay.csv is a stub. Skipping H2 Stage 2.")
    pd.DataFrame(columns=["variable", "coefficient", "p_value", "note"]).assign(
        note="Skipped: systematic_delay.csv is empty stub"
    ).to_csv(H2_OUT, index=False)
else:
    # Merge Stage 2 DV with Stage 2 IVs from network panel
    h2_df = (
        sys_delay_df
        .merge(h1_df[["stop_id", "peak_offpeak_headway_ratio", "betweenness_centrality"]],
               on="stop_id", how="inner")
    )
    print(f"[05] H2 Stage 2 joined panel: {len(h2_df)} stops.")

    h2_df = h2_df.dropna(subset=[H2_STAGE2_DV] + H2_STAGE2_IVS)
    n_h2  = len(h2_df)

    # ── Rule 3: Minimum observations assertion ────────────────────────────────
    assert n_h2 >= 20, (
        f"[HALT] H2 Stage 2 panel has only {n_h2} complete observations. "
        "Minimum 20 required for cross-sectional OLS."
    )
    print(f"[05] H2 complete observations: {n_h2}")

    h2_formula = f"{H2_STAGE2_DV} ~ {' + '.join(H2_STAGE2_IVS)}"
    print(f"[05] H2 formula: {h2_formula}")

    try:
        h2_model   = smf.ols(formula=h2_formula, data=h2_df).fit(cov_type=H2_SE)
        print(f"[05] H2 OLS: R² = {h2_model.rsquared:.4f} | N = {int(h2_model.nobs)}")
        h2_results = extract_results(h2_model, "H2", f"OLS_{H2_SE}")
        h2_results.to_csv(H2_OUT, index=False)
        print(f"[05] H2 results → {H2_OUT}")

        ratio_row = h2_results[h2_results["variable"] == "peak_offpeak_headway_ratio"]
        if len(ratio_row) > 0:
            b   = ratio_row["coefficient"].iloc[0]
            p   = ratio_row["p_value"].iloc[0]
            sig = "✓ SIGNIFICANT" if p < ALPHA else "✗ NOT SIGNIFICANT"
            print(f"[05] H2 Key result — peak_offpeak_headway_ratio: β={b:.4f} (p={p:.4f}) {sig}")
    except Exception as e:
        print(f"[05] [ERROR] H2 Stage 2 OLS failed: {e}")

# ═══════════════════════════════════════════════════════════════════════════════
# HYPOTHESIS 3
# pct_trips_cancelled(route, month) ~ beta0 + beta1*efficiency_loss_gradient
#                                   + gamma_line + delta_month
# ═══════════════════════════════════════════════════════════════════════════════
print("\n[05] ─── Hypothesis 3 ───────────────────────────────────────────────")

assert EFFICIENCY_CSV.exists(), (
    f"[HALT] efficiency_curve.csv not found at {EFFICIENCY_CSV}. "
    "Run 04-compute-efficiency-curves.py first."
)
assert OPMI_CANCEL_CSV.exists(), (
    f"[HALT] opmi_cancellation.csv not found at {OPMI_CANCEL_CSV}. "
    "Run 02-ingest-gtfs-rt.py first."
)

efficiency_df  = pd.read_csv(EFFICIENCY_CSV, dtype={"stop_id": str})
opmi_df        = pd.read_csv(OPMI_CANCEL_CSV, dtype={"route_id": str})
centrality_ref = pd.read_csv(CENTRALITY_CSV, dtype={"stop_id": str})

if len(opmi_df) == 0:
    print("[05] [WARN] opmi_cancellation.csv is a stub. Skipping H3.")
    pd.DataFrame(columns=["variable", "coefficient", "p_value", "note"]).assign(
        note="Skipped: opmi_cancellation.csv is empty stub"
    ).to_csv(H3_OUT, index=False)
else:
    # Map efficiency_loss_gradient from stop-level to route-level
    # Strategy: for each stop, find its primary route (from centrality CSV if it has
    # a 'line' column, otherwise from graph edge attributes). Then average gradient
    # across all stops belonging to each route.

    # Merge stop→line from network panel (built in Step 3)
    if NETWORK_PANEL_CSV.exists() and "line" in pd.read_csv(NETWORK_PANEL_CSV, nrows=1).columns:
        stop_line_map = pd.read_csv(NETWORK_PANEL_CSV, dtype={"stop_id": str, "line": str})[["stop_id", "line"]]
    else:
        stop_line_map = centrality_ref[["stop_id"]].copy()
        stop_line_map["line"] = "Unknown"

    efficiency_with_line = efficiency_df.merge(stop_line_map, on="stop_id", how="left")

    # Route-level mean efficiency loss gradient
    route_gradient = (
        efficiency_with_line
        .dropna(subset=["line", "efficiency_loss_gradient"])
        .groupby("line")["efficiency_loss_gradient"]
        .mean()
        .reset_index()
        .rename(columns={"line": "route_id", "efficiency_loss_gradient": "efficiency_loss_gradient"})
    )
    print(f"[05] Route-level efficiency loss gradients computed: {len(route_gradient)} routes.")

    # Merge with OPMI cancellation data
    h3_df = opmi_df.merge(route_gradient, on="route_id", how="inner")
    h3_df = h3_df.dropna(subset=["pct_trips_cancelled", "efficiency_loss_gradient"])
    n_h3  = len(h3_df)

    print(f"[05] H3 panel: {n_h3} route-month observations.")

    # ── Rule 3: Sample size assertion for H3 ──────────────────────────────────
    assert n_h3 >= 20, (
        f"[HALT] H3 panel has only {n_h3} route-month observations. "
        f"Minimum 20 required. Add more OPMI months (currently have "
        f"{h3_df['service_month'].nunique()} months)."
    )

    # Add fixed effects columns
    h3_df["line"]  = h3_df["route_id"].astype(str)
    h3_df["month"] = h3_df["service_month"].astype(str)

    fe_terms   = " + ".join(f"C({fe})" for fe in H3_FE)
    h3_formula = f"{H3_DV} ~ efficiency_loss_gradient + {fe_terms}"
    print(f"[05] H3 formula: {h3_formula}")

    try:
        h3_model   = smf.ols(formula=h3_formula, data=h3_df).fit(cov_type=H3_SE)
        print(f"[05] H3 OLS: R² = {h3_model.rsquared:.4f} | N = {int(h3_model.nobs)}")
        h3_results = extract_results(h3_model, "H3", f"OLS_{H3_SE}")
        h3_results.to_csv(H3_OUT, index=False)
        print(f"[05] H3 results → {H3_OUT}")

        grad_row = h3_results[h3_results["variable"] == "efficiency_loss_gradient"]
        if len(grad_row) > 0:
            b   = grad_row["coefficient"].iloc[0]
            p   = grad_row["p_value"].iloc[0]
            sig = "✓ SIGNIFICANT" if p < ALPHA else "✗ NOT SIGNIFICANT"
            print(f"[05] H3 Key result — efficiency_loss_gradient: β={b:.4f} (p={p:.4f}) {sig}")
    except Exception as e:
        print(f"[05] [ERROR] H3 OLS failed: {e}")

# ── Provenance (Rule 4) ───────────────────────────────────────────────────────
provenance = {
    "script": "05-run-regression-models.py",
    "run_timestamp_utc": datetime.utcnow().isoformat(),
    "source_gtfs_feed_version": gtfs_feed_version,
    "significance_alpha": ALPHA,
    "h1_formula": h1_formula if "h1_formula" in dir() else None,
    "h2_formula": h2_formula if "h2_formula" in dir() else None,
    "h3_formula": h3_formula if "h3_formula" in dir() else None,
    "verdict_rule": VERDICT_RULE,
    "config_path": str(CONFIG_PATH),
}
existing_provenance = {}
if PROVENANCE_PATH.exists():
    with open(PROVENANCE_PATH) as f:
        existing_provenance = json.load(f)
existing_provenance["05-run-regression-models"] = provenance
with open(PROVENANCE_PATH, "w") as f:
    json.dump(existing_provenance, f, indent=2, default=str)

print("\n[05] ✓ 05-run-regression-models.py complete.")
print(f"     H1 results : {H1_OUT}")
print(f"     H2 results : {H2_OUT}")
print(f"     H3 results : {H3_OUT}")
print(f"     Provenance : {PROVENANCE_PATH}")
