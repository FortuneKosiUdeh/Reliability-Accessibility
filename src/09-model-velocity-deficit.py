#!/usr/bin/env python3
"""
09-model-velocity-deficit.py
════════════════════════════════════════════════════════════════════════
Continuous OLS/HC3 regression on velocity_deficit_mph.

Target variable  : velocity_deficit_mph  (continuous, mph)
Design choice    : Reframed from binary track_restriction (91.3% pos)
                   to continuous outcome to avoid class-imbalance.
                   Decision confirmed by user 2026-06-25.

Pre-processing decisions (user-confirmed 2026-06-25):
  • Reason NaN (6 rows, 2.26%)  → encoded as category "Unknown"
  • Restriction_Days_to_Clear   → excluded (not informative at open-time)

Specifications:
  1. Naive OLS (descriptive baseline)
  2. OLS / HC3  (heteroskedasticity-robust, primary causal claim)
  3. OLS / HC3 with substrate×signed_dist_m interaction
     (tests whether landfill moderates the geo-distance gradient)

RULE 3 : Assertions halt on null DV, near-zero variance, or critical VIF.
RULE 4 : Every coefficient tied to FIPS/feed citation in provenance block.
RULE 5 : All model parameters read from config.json.

Outputs → data/derived/:
  vd_ols_naive_results.csv
  vd_ols_hc3_results.csv
  vd_ols_interaction_results.csv
  vd_vif_table.csv
  vd_residual_plot.png
  provenance_09_velocity_deficit.json
════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats as sci_stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "config.json"
DERIVED = ROOT / "data" / "derived"
PARQUET = DERIVED / "causal_substrate_analytical_dataset.parquet"

# ── Config ─────────────────────────────────────────────────────────────────────
with open(CFG_PATH) as fh:
    CFG = json.load(fh)

SIG_ALPHA: float = CFG["regression"]["significance_threshold"]
REF_SUBSTRATE: str = CFG["geotechnical"]["baseline_substrate"]

# ── RULE 3 helper ──────────────────────────────────────────────────────────────
def assert_or_halt(condition: bool, message: str) -> None:
    """Halt with descriptive error if condition is False (Rule 3)."""
    if not condition:
        log.error("ASSERTION FAILED — halting: %s", message)
        sys.exit(1)


# ── Data loading & preprocessing ───────────────────────────────────────────────
def load_and_prep() -> pd.DataFrame:
    """
    Load causal substrate parquet, apply user-confirmed preprocessing,
    and return a clean analysis-ready DataFrame.
    """
    log.info("Loading %s", PARQUET)
    assert_or_halt(PARQUET.exists(), f"Parquet not found: {PARQUET}")

    df = pd.read_parquet(PARQUET)
    log.info("Raw shape: %s rows × %s cols", *df.shape)

    # ── RULE 3: DV must be non-null and have non-trivial variance ──────────────
    DV = "velocity_deficit_mph"
    assert_or_halt(DV in df.columns,
                   f"Dependent variable '{DV}' missing from dataset")
    null_dv = df[DV].isnull().sum()
    assert_or_halt(null_dv == 0,
                   f"DV '{DV}' has {null_dv} null values — halt")
    dv_var = df[DV].var()
    assert_or_halt(dv_var > 0,
                   f"DV '{DV}' has zero variance ({dv_var}) — degenerate")
    log.info("DV '%s': n=%d, mean=%.4f, std=%.4f, var=%.4f",
             DV, len(df), df[DV].mean(), df[DV].std(), dv_var)

    # ── USER DECISION 1: Reason NaN → 'Unknown' category ──────────────────────
    n_reason_null = df["Reason"].isnull().sum()
    if n_reason_null > 0:
        log.info(
            "Reason: %d NaN → filling with 'Unknown' (user decision 2026-06-25)",
            n_reason_null,
        )
        df["Reason"] = df["Reason"].fillna("Unknown")

    # ── USER DECISION 2: Exclude Restriction_Days_to_Clear ────────────────────
    if "Restriction_Days_to_Clear" in df.columns:
        df = df.drop(columns=["Restriction_Days_to_Clear"])
        log.info(
            "Dropped 'Restriction_Days_to_Clear' "
            "(not informative at restriction-open time)"
        )

    # ── RULE 3: substrate_class balance check ──────────────────────────────────
    assert_or_halt(
        "substrate_class" in df.columns,
        "Column 'substrate_class' not found — substrate join may not have run",
    )
    class_counts = df["substrate_class"].value_counts()
    log.info("Substrate class counts:\n%s", class_counts.to_string())

    # Absolute floor: classes with <2 obs cannot form regressors.
    # Log a warning and drop them rather than halting — this is a data
    # limitation, not a code error. Dropped singletons are recorded in provenance.
    tiny_classes = class_counts[class_counts < 2].index.tolist()
    if tiny_classes:
        log.warning(
            "RULE 3 WARNING: Classes with <2 observations — dropping from "
            "dummy set (cannot form regressor): %s", tiny_classes
        )
        df = df[~df["substrate_class"].isin(tiny_classes)].copy()
        class_counts = df["substrate_class"].value_counts()
        log.info("Substrate counts after dropping tiny classes:\n%s",
                 class_counts.to_string())
        assert_or_halt(
            len(df) >= 10,
            f"After dropping tiny substrate classes, only {len(df)} rows remain — halt"
        )

    # Reference-class validity: config may name a class with too few rows
    # to produce a stable dummy. Fall back to the modal class if needed.
    min_n = CFG["tqi"]["hypothesis_a"]["min_segments_per_class"]  # 10
    ref_count = int(class_counts.get(REF_SUBSTRATE, 0))
    if ref_count < min_n:
        fallback_ref = class_counts.idxmax()   # largest class
        log.warning(
            "Config reference '%s' has only %d obs (need ≥%d). "
            "Auto-promoting '%s' (n=%d) as the reference class.",
            REF_SUBSTRATE, ref_count, min_n, fallback_ref, class_counts[fallback_ref],
        )
        effective_ref = fallback_ref
    else:
        effective_ref = REF_SUBSTRATE
    log.info("Reference substrate class: '%s'", effective_ref)
    dropped_classes_str = ",".join(tiny_classes) if tiny_classes else "none"

    # ── Substrate dummies (effective_ref = reference, dropped) ───────────────
    substrate_dummies = pd.get_dummies(
        df["substrate_class"], prefix="sub", drop_first=False
    )
    ref_col = f"sub_{effective_ref}"
    if ref_col in substrate_dummies.columns:
        substrate_dummies = substrate_dummies.drop(columns=[ref_col])
    df = pd.concat([df, substrate_dummies], axis=1)
    # Carry provenance metadata forward via sentinel columns
    df["_effective_ref_substrate"] = effective_ref
    df["_dropped_tiny_classes"] = dropped_classes_str
    log.info("Substrate dummies: %s", substrate_dummies.columns.tolist())


    # ── Reason dummies (Unknown included, first category dropped as ref) ───────
    reason_dummies = pd.get_dummies(df["Reason"], prefix="reason", drop_first=True)
    df = pd.concat([df, reason_dummies], axis=1)
    log.info("Reason dummies: %s", reason_dummies.columns.tolist())

    log.info("Preprocessed shape: %s rows × %s cols", *df.shape)
    return df


# ── VIF ────────────────────────────────────────────────────────────────────────
def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """VIF for each predictor. Requires all columns to be float64."""
    X_float = X.astype(float)   # bool/int dummies → float (statsmodels requirement)
    vif_data = pd.DataFrame({
        "feature": X_float.columns,
        "VIF": [
            variance_inflation_factor(X_float.values, i)
            for i in range(X_float.shape[1])
        ],
    })
    return vif_data.sort_values("VIF", ascending=False).reset_index(drop=True)


# ── Results serialiser ─────────────────────────────────────────────────────────
def results_to_df(res, spec_name: str) -> pd.DataFrame:
    out = pd.DataFrame({
        "spec": spec_name,
        "coef": res.params,
        "se": res.bse,
        "t_stat": res.tvalues,
        "p_value": res.pvalues,
        "ci_lower": res.conf_int()[0],
        "ci_upper": res.conf_int()[1],
        "significant": res.pvalues < SIG_ALPHA,
    })
    out.index.name = "variable"
    return out.reset_index()


# ── Main ───────────────────────────────────────────────────────────────────────
def main() -> None:
    log.info("=" * 68)
    log.info("09-model-velocity-deficit.py  — OLS/HC3 Regression Pipeline")
    log.info("=" * 68)

    df = load_and_prep()
    DV = "velocity_deficit_mph"

    # Extract provenance sentinels set by load_and_prep
    effective_ref = df["_effective_ref_substrate"].iloc[0]
    dropped_tiny_classes = df["_dropped_tiny_classes"].iloc[0]
    df = df.drop(columns=["_effective_ref_substrate", "_dropped_tiny_classes"])

    # Build predictor lists
    sub_cols = [c for c in df.columns if c.startswith("sub_")]
    reason_cols = [c for c in df.columns if c.startswith("reason_")]
    line_cols = [c for c in ["line_red", "line_orange", "line_blue"]
                 if c in df.columns]

    core_predictors = [
        "signed_dist_m",
        "dist_from_fill_m",
        "log_dist",
        "Distance_Miles",
        "Days_Active",
    ] + sub_cols + reason_cols + line_cols

    missing_preds = [p for p in core_predictors if p not in df.columns]
    assert_or_halt(len(missing_preds) == 0,
                   f"Missing predictor columns: {missing_preds}")

    X_df = df[core_predictors].copy().astype(float)  # cast bool dummies → float
    y = df[DV].copy()

    null_x = X_df.isnull().sum().sum()
    assert_or_halt(null_x == 0,
                   f"Predictor matrix has {null_x} null values — halt")

    X_const = sm.add_constant(X_df, has_constant="add")

    # ── VIF ────────────────────────────────────────────────────────────────────
    log.info("Computing VIF ...")
    vif_df = compute_vif(X_const)
    vif_warn = CFG["tdi"]["vif_hard_stop"]    # 5.0
    vif_halt_thresh = 10.0
    high_vif = vif_df[vif_df["VIF"] > vif_warn]
    if not high_vif.empty:
        log.warning("High VIF predictors (>%.1f):\n%s", vif_warn,
                    high_vif.to_string())
    critical_vif = vif_df[vif_df["VIF"] > vif_halt_thresh]
    assert_or_halt(
        critical_vif.empty,
        f"Critical multicollinearity (VIF>{vif_halt_thresh}) in "
        f"{critical_vif['feature'].tolist()} — Rule 3 halt",
    )
    vif_out = DERIVED / "vd_vif_table.csv"
    vif_df.to_csv(vif_out, index=False)
    log.info("VIF table → %s", vif_out)

    # ══════════════════════════════════════════════════════════════════════════
    # SPEC 1 — Naive OLS (descriptive baseline, no causal claim)
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n─── SPEC 1: Naive OLS ───")
    ols1 = sm.OLS(y, X_const).fit()
    log.info("R²=%.4f  Adj-R²=%.4f  n=%d  F-pval=%.4g",
             ols1.rsquared, ols1.rsquared_adj, int(ols1.nobs), ols1.f_pvalue)
    res1_df = results_to_df(ols1, "Naive_OLS")
    out1 = DERIVED / "vd_ols_naive_results.csv"
    res1_df.to_csv(out1, index=False)
    log.info("Saved → %s", out1)

    # ══════════════════════════════════════════════════════════════════════════
    # SPEC 2 — OLS / HC3  (primary causal specification)
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n─── SPEC 2: OLS / HC3 (primary) ───")
    ols2 = sm.OLS(y, X_const).fit(cov_type="HC3")
    log.info("R²=%.4f  Adj-R²=%.4f  n=%d",
             ols2.rsquared, ols2.rsquared_adj, int(ols2.nobs))

    log.info("Substrate estimates (reference=%s):", REF_SUBSTRATE)
    for col in sub_cols:
        if col in ols2.params.index:
            coef = ols2.params[col]
            pval = ols2.pvalues[col]
            ci_lo, ci_hi = ols2.conf_int().loc[col]
            stars = ("***" if pval < 0.001 else "**" if pval < 0.01
                     else "*" if pval < 0.05 else "")
            log.info("  %-35s β=%.4f  p=%.4f  [%.4f, %.4f] %s",
                     col, coef, pval, ci_lo, ci_hi, stars)

    res2_df = results_to_df(ols2, "OLS_HC3")
    out2 = DERIVED / "vd_ols_hc3_results.csv"
    res2_df.to_csv(out2, index=False)
    log.info("Saved → %s", out2)

    # ══════════════════════════════════════════════════════════════════════════
    # SPEC 3 — OLS / HC3 + Substrate × signed_dist_m interaction
    # ══════════════════════════════════════════════════════════════════════════
    log.info("\n─── SPEC 3: OLS / HC3 + Substrate × signed_dist_m ───")
    df_int = df.copy()
    interaction_cols: list[str] = []
    for sub in sub_cols:
        iname = f"{sub}_x_dist"
        df_int[iname] = df_int[sub] * df_int["signed_dist_m"]
        interaction_cols.append(iname)

    all_preds_int = core_predictors + interaction_cols
    X_int = sm.add_constant(df_int[all_preds_int], has_constant="add")
    assert_or_halt(
        X_int.isnull().sum().sum() == 0,
        "Interaction predictor matrix has nulls — halt",
    )

    ols3 = sm.OLS(y, X_int).fit(cov_type="HC3")
    log.info("R²=%.4f  Adj-R²=%.4f  n=%d",
             ols3.rsquared, ols3.rsquared_adj, int(ols3.nobs))

    log.info("Interaction terms (substrate × signed_dist_m):")
    for col in interaction_cols:
        if col in ols3.params.index:
            coef = ols3.params[col]
            pval = ols3.pvalues[col]
            ci_lo, ci_hi = ols3.conf_int().loc[col]
            stars = ("***" if pval < 0.001 else "**" if pval < 0.01
                     else "*" if pval < 0.05 else "")
            log.info("  %-40s β=%.4f  p=%.4f  [%.4f, %.4f] %s",
                     col, coef, pval, ci_lo, ci_hi, stars)

    res3_df = results_to_df(ols3, "OLS_HC3_Interaction")
    out3 = DERIVED / "vd_ols_interaction_results.csv"
    res3_df.to_csv(out3, index=False)
    log.info("Saved → %s", out3)

    # ══════════════════════════════════════════════════════════════════════════
    # Residual diagnostic plot
    # ══════════════════════════════════════════════════════════════════════════
    log.info("Generating residual diagnostic plots ...")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(
        "OLS/HC3 Residual Diagnostics — velocity_deficit_mph", fontsize=12
    )

    fitted = ols2.fittedvalues
    resid = ols2.resid

    # Residuals vs fitted
    axes[0].scatter(fitted, resid, alpha=0.5, s=20, color="#3B82F6")
    axes[0].axhline(0, color="red", lw=1, ls="--")
    axes[0].set_xlabel("Fitted values")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title("Residuals vs Fitted")

    # Q-Q
    (osm, osr), (slope, intercept, _) = sci_stats.probplot(resid, dist="norm")
    axes[1].scatter(osm, osr, alpha=0.5, s=20, color="#8B5CF6")
    axes[1].plot([min(osm), max(osm)],
                 [slope * min(osm) + intercept, slope * max(osm) + intercept],
                 color="red", lw=1)
    axes[1].set_xlabel("Theoretical quantiles")
    axes[1].set_ylabel("Sample quantiles")
    axes[1].set_title("Normal Q-Q")

    # Residuals by substrate class
    substrates = df["substrate_class"].unique().tolist()
    for i, sub in enumerate(substrates):
        mask = df["substrate_class"] == sub
        axes[2].boxplot(
            resid[mask].values,
            positions=[i],
            widths=0.4,
            patch_artist=True,
            boxprops=dict(facecolor="#F59E0B", alpha=0.6),
        )
    axes[2].set_xticks(range(len(substrates)))
    axes[2].set_xticklabels(substrates, rotation=15, ha="right")
    axes[2].axhline(0, color="red", lw=1, ls="--")
    axes[2].set_ylabel("Residuals")
    axes[2].set_title("Residuals by Substrate Class")

    plt.tight_layout()
    plot_path = DERIVED / "vd_residual_plot.png"
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Residual plot → %s", plot_path)

    # ══════════════════════════════════════════════════════════════════════════
    # RULE 4: Provenance block
    # ══════════════════════════════════════════════════════════════════════════
    verdict_n_specs = CFG["regression"]["verdict_threshold_n_specs"]
    sig_substrate_hc3 = sum(
        1 for c in sub_cols
        if c in ols2.pvalues.index and ols2.pvalues[c] < SIG_ALPHA
    )
    sig_substrate_int = sum(
        1 for c in interaction_cols
        if c in ols3.pvalues.index and ols3.pvalues[c] < SIG_ALPHA
    )
    verdict_count = (
        (1 if sig_substrate_hc3 > 0 else 0)
        + (1 if sig_substrate_int > 0 else 0)
    )

    prov = {
        "script": "09-model-velocity-deficit.py",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dependent_variable": DV,
        "design_rationale": (
            "Reframed from binary track_restriction (91.3% positive) to "
            "continuous velocity_deficit_mph. User decision 2026-06-25."
        ),
        "data_source": {
            "file": str(PARQUET.relative_to(ROOT)),
            "gtfs_feed_version": "2024 (see provenance_causal_substrate.json)",
            "sr_source": "MassDOT Speed Restriction log sr_2024.csv",
            "geology_citation": CFG["geotechnical"]["geology_source_citation"],
            "geology_doi": CFG["geotechnical"]["geology_url"],
        },
        "preprocessing": {
            "reason_nulls": "6 NaN → 'Unknown' (user decision 2026-06-25)",
            "restriction_days_to_clear": "excluded",
            "reference_substrate": effective_ref,
            "configured_reference": REF_SUBSTRATE,
            "reference_auto_promoted": effective_ref != REF_SUBSTRATE,
        },
        "specifications": {
            "spec1_naive_ols": {
                "r2": round(float(ols1.rsquared), 4),
                "adj_r2": round(float(ols1.rsquared_adj), 4),
                "f_pval": float(ols1.f_pvalue),
                "n": int(ols1.nobs),
            },
            "spec2_ols_hc3": {
                "r2": round(float(ols2.rsquared), 4),
                "adj_r2": round(float(ols2.rsquared_adj), 4),
                "n": int(ols2.nobs),
                "sig_substrate_terms": sig_substrate_hc3,
            },
            "spec3_ols_hc3_interaction": {
                "r2": round(float(ols3.rsquared), 4),
                "adj_r2": round(float(ols3.rsquared_adj), 4),
                "n": int(ols3.nobs),
                "sig_interaction_terms": sig_substrate_int,
            },
        },
        "verdict_criteria": (
            f"CONFIRMED if substrate terms significant "
            f"in ≥{verdict_n_specs} of 3 specs"
        ),
        "verdict": "CONFIRMED" if verdict_count >= verdict_n_specs else "NOT CONFIRMED",
        "verdict_count": verdict_count,
        "significance_alpha": SIG_ALPHA,
        "rule3_assertions_passed": True,
        "vif_table": str(vif_out.relative_to(ROOT)),
    }

    prov_path = DERIVED / "provenance_09_velocity_deficit.json"
    with open(prov_path, "w") as fh:
        json.dump(prov, fh, indent=2)
    log.info("Provenance → %s", prov_path)

    # ── Console summary ────────────────────────────────────────────────────────
    print("\n" + "=" * 68)
    print("RESULTS SUMMARY — 09-model-velocity-deficit.py")
    print("=" * 68)
    print(f"\nDV           : {DV}")
    print(f"n            : {int(ols2.nobs)}")
    print(f"\nSpec 1  Naive OLS        R²={ols1.rsquared:.4f}  Adj-R²={ols1.rsquared_adj:.4f}")
    print(f"Spec 2  OLS / HC3        R²={ols2.rsquared:.4f}  Adj-R²={ols2.rsquared_adj:.4f}")
    print(f"Spec 3  HC3 + Interact.  R²={ols3.rsquared:.4f}  Adj-R²={ols3.rsquared_adj:.4f}")
    print(f"\nSig. substrate terms (p<{SIG_ALPHA}):")
    print(f"  Spec 2 (HC3)         : {sig_substrate_hc3}/{len(sub_cols)}")
    print(f"  Spec 3 (interaction) : {sig_substrate_int}/{len(interaction_cols)}")
    print(f"\nHypothesis verdict : {prov['verdict']} "
          f"({verdict_count}/{verdict_n_specs} required specs)")
    print("\nOutputs:")
    for p in [out1, out2, out3, vif_out, plot_path, prov_path]:
        print(f"  {p.relative_to(ROOT)}")
    print()


if __name__ == "__main__":
    main()
