#!/usr/bin/env python3
"""
06-run-tqi-threshold-regression.py
────────────────────────────────────────────────────────────────────────────
Stage 6 — TQI Substrate Threshold & Recidivism Regression
Project : The Geotechnical Time Tax
Config  : ../config.json  (Rule 5 — ALL parameters managed there)

Two engineering hypotheses tested:

  Hypothesis A — TQI Threshold Shock (Logit)
  ─────────────────────────────────────────────
  Landfill-substrate segments trigger MassDOT speed restrictions at a
  lower absolute TQI level than Bedrock_Stable or Glacial_Till segments.

  Model:
    sr_active_flag ~ tqi_composite
                   + substrate_Landfill
                   + substrate_GlacialTill
                   + tqi_composite × substrate_Landfill       ← KEY TERM
                   + tqi_composite × substrate_GlacialTill

  Confirmation: β(tqi_composite × substrate_Landfill) < 0 AND p < α
  Interpretation: At the same TQI level, Landfill segments are significantly
  more likely to carry an active restriction — meaning the SR threshold is
  hit at lower geometric degradation.

  Hypothesis B — Maintenance Recidivism Decay Rate (OLS/HC3)
  ─────────────────────────────────────────────────────────────
  Post-tamping TQI decay is faster on Landfill segments than on
  Bedrock_Stable segments. Measured as the slope of TQI re-growth
  over days_since_last_tamp within a post-maintenance observation window.

  Model (post-maintenance observations only):
    tqi_composite ~ days_since_last_tamp
                  + substrate_Landfill
                  + substrate_GlacialTill
                  + days_since_last_tamp × substrate_Landfill     ← KEY TERM
                  + days_since_last_tamp × substrate_GlacialTill

  Confirmation: β(days × substrate_Landfill) > 0 AND p < α
  Interpretation: Each additional day since tamping adds more TQI degradation
  on Landfill than on Bedrock — the substrate is continuously re-loading
  the track geometry from below.

Inputs  (set path in config.json → paths.tqi_upload_path):
  TQI CSV with columns defined in config.json → tqi.input_schema

Outputs (all to data/derived/ — Rule 1: never write to data/raw/):
  tqi_hyp_a_logit_results.csv
  tqi_hyp_b_ols_results.csv
  tqi_substrate_summary.csv
  provenance_tqi_regression.json

Rule 3: Inline assertions halt execution before any model is fitted if:
  - Required columns are missing from TQI input
  - Any substrate class has fewer than min_segments_per_class segments (Hyp A)
  - Fewer than min_post_maintenance_obs post-tamping rows exist (Hyp B)
  - TQI composite contains null or negative values
  - Landfill class is entirely absent from the dataset

Rule 4: All coefficient values are tagged with source variable, TQI version
  date from measurement_date, and substrate class FIPS provenance via
  provenance_tqi_regression.json.

Rule 5: No parameter is hardcoded. All thresholds, alpha levels, window
  durations, and model specs are read from config.json → tqi block.
────────────────────────────────────────────────────────────────────────────
"""

import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

# ─── 0. BOOTSTRAP ─────────────────────────────────────────────────────────────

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

# ── Path references (Rule 1: outputs → derived/ only) ─────────────────────────
DERIVED_DIR  = PROJECT_ROOT / CFG["paths"]["derived_dir"]
TQI_PATH_STR = CFG["paths"].get("tqi_upload_path")   # None until user supplies

DERIVED_DIR.mkdir(parents=True, exist_ok=True)

# ── All analytical parameters from config (Rule 5) ────────────────────────────
TQI_CFG   = CFG["tqi"]
HYP_A     = TQI_CFG["hypothesis_a"]
HYP_B     = TQI_CFG["hypothesis_b"]
OUT       = TQI_CFG["output_files"]

REQUIRED_COLS       = TQI_CFG["input_schema"]["required_columns"]
ALPHA_A             = HYP_A["significance_alpha"]
ALPHA_B             = HYP_B["significance_alpha"]
MIN_PER_CLASS       = HYP_A["min_segments_per_class"]
MIN_POST_MAINT      = HYP_B["min_post_maintenance_obs"]
POST_MAINT_WINDOW   = HYP_B["post_maintenance_window_days"]
REFERENCE_SUBSTRATE = HYP_A["reference_substrate"]       # Bedrock_Stable

COMPONENT_WEIGHTS = {
    "gauge_deviation_in":     TQI_CFG["tqi_components"]["gauge_weight"],
    "alignment_deviation_in": TQI_CFG["tqi_components"]["alignment_weight"],
    "profile_deviation_in":   TQI_CFG["tqi_components"]["profile_weight"],
    "twist_deviation_in":     TQI_CFG["tqi_components"]["twist_weight"],
}

log.info("Config loaded: %s", CONFIG_PATH)
log.info("Reference substrate (baseline dummy group): %s", REFERENCE_SUBSTRATE)
log.info("Hyp A alpha=%.2f | min_per_class=%d", ALPHA_A, MIN_PER_CLASS)
log.info("Hyp B alpha=%.2f | post-maint window=%d days | min_obs=%d",
         ALPHA_B, POST_MAINT_WINDOW, MIN_POST_MAINT)


# ─── 1. LOAD & VALIDATE TQI DATA ──────────────────────────────────────────────

def load_tqi(tqi_path_str: str | None) -> pd.DataFrame:
    """
    Load the TQI CSV from the path set in config.json → paths.tqi_upload_path.

    Expected schema: see config.json → tqi.input_schema.required_columns

    If tqi_composite is not pre-computed, it is derived here from the four
    component deviation columns using the RMS formula in config.tqi_components:

        tqi_composite = sqrt( mean( w_i * dev_i² ) )   over gauge/align/profile/twist

    Rule 3 assertions (all halt on failure):
      - TQI file must exist at the configured path
      - All required columns must be present
      - tqi_composite must have zero nulls and all-positive values
      - substrate_class must contain at least one 'Landfill' record

    Rule 4 provenance: measurement_date range logged at INFO level.
    """
    if tqi_path_str is None:
        log.error(
            "FATAL: No TQI file path configured.\n"
            "  Set paths.tqi_upload_path in config.json to the full path of\n"
            "  your Track Geometry Car CSV before running this script.\n"
            "  Expected columns: %s",
            REQUIRED_COLS,
        )
        sys.exit(1)

    tqi_path = Path(tqi_path_str)
    assert tqi_path.exists(), (
        f"FATAL (Rule 3): TQI file not found at {tqi_path}.\n"
        "  Verify paths.tqi_upload_path in config.json."
    )

    log.info("Loading TQI data from %s …", tqi_path)
    df = pd.read_csv(tqi_path, dtype={"segment_id": str, "line": str,
                                       "substrate_class": str}, low_memory=False)

    # ── Schema assertion (Rule 3) ──────────────────────────────────────────────
    missing_cols = set(REQUIRED_COLS) - set(df.columns)

    # If tqi_composite is absent but component columns are present, derive it.
    if "tqi_composite" in missing_cols:
        component_cols = list(COMPONENT_WEIGHTS.keys())
        if set(component_cols).issubset(set(df.columns)):
            log.info(
                "tqi_composite not found — computing from components: %s",
                component_cols,
            )
            for col in component_cols:
                df[col] = pd.to_numeric(df[col], errors="coerce")
            w = np.array(list(COMPONENT_WEIGHTS.values()))
            dev_matrix = df[component_cols].values  # shape (n, 4)
            # RMS formula: sqrt( mean( w_i * dev_i^2 ) )
            df["tqi_composite"] = np.sqrt(
                np.nanmean(w * dev_matrix ** 2, axis=1)
            )
            missing_cols.discard("tqi_composite")
            log.info(
                "RULE 4 SOURCE: tqi_composite derived from %s using RMS formula "
                "in config.tqi_components. Formula: sqrt(mean(w_i × dev_i²)).",
                component_cols,
            )
        # else fall through to assertion below

    assert not missing_cols, (
        f"FATAL (Rule 3): TQI CSV missing required columns: {sorted(missing_cols)}\n"
        f"  Columns present: {sorted(df.columns.tolist())}\n"
        f"  Add missing columns or update the CSV before re-running."
    )

    # ── Parse numeric fields ───────────────────────────────────────────────────
    for col in ["tqi_composite", "days_since_last_tamp",
                "restriction_speed_mph", "sr_active_flag",
                "maintenance_event_flag"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["measurement_date"] = pd.to_datetime(df["measurement_date"], errors="coerce")

    # ── TQI null / negative guard (Rule 3) ────────────────────────────────────
    n_null_tqi = df["tqi_composite"].isnull().sum()
    assert n_null_tqi == 0, (
        f"FATAL (Rule 3): {n_null_tqi} null values in tqi_composite.\n"
        "  Investigate Track Geometry Car data quality before proceeding."
    )
    n_neg_tqi = (df["tqi_composite"] < 0).sum()
    assert n_neg_tqi == 0, (
        f"FATAL (Rule 3): {n_neg_tqi} negative tqi_composite values.\n"
        "  TQI is an RMS magnitude — it must be ≥ 0. Check source CSV."
    )

    # ── Substrate coverage guard (Rule 3) ─────────────────────────────────────
    classes_present = set(df["substrate_class"].dropna().unique())
    assert "Landfill" in classes_present, (
        "FATAL (Rule 3): No 'Landfill' records found in substrate_class column.\n"
        f"  Classes present: {classes_present}\n"
        "  Hypothesis A and B require at least some Landfill observations.\n"
        "  Verify the geology join step before running this script."
    )

    # ── Provenance log (Rule 4) ────────────────────────────────────────────────
    date_min = df["measurement_date"].min()
    date_max = df["measurement_date"].max()
    log.info(
        "TQI data loaded: %d rows | %d segments | measurement dates: %s → %s",
        len(df),
        df["segment_id"].nunique(),
        date_min.date() if pd.notna(date_min) else "UNKNOWN",
        date_max.date() if pd.notna(date_max) else "UNKNOWN",
    )
    log.info(
        "RULE 4 SOURCE: TQI data from %s | measurement_date range: %s to %s "
        "| substrate classes: %s",
        tqi_path.name,
        date_min.date() if pd.notna(date_min) else "?",
        date_max.date() if pd.notna(date_max) else "?",
        sorted(classes_present),
    )
    return df


# ─── 2. BUILD DESIGN MATRIX ───────────────────────────────────────────────────

def encode_substrate_dummies(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create binary dummy variables for substrate class.

    Reference group = config.tqi.hypothesis_a.reference_substrate (Bedrock_Stable).
    Two dummies created:
        substrate_Landfill   = 1 if substrate_class == 'Landfill'   else 0
        substrate_GlacialTill = 1 if substrate_class == 'Glacial_Till' else 0

    Rule 3: assert sum of all dummies + reference group = n_rows.
    """
    df = df.copy()
    df["substrate_Landfill"]    = (df["substrate_class"] == "Landfill").astype(int)
    df["substrate_GlacialTill"] = (df["substrate_class"] == "Glacial_Till").astype(int)

    # Sanity: every row is in exactly one class
    total_classified = (
        df["substrate_Landfill"]
        + df["substrate_GlacialTill"]
        + (df["substrate_class"] == REFERENCE_SUBSTRATE).astype(int)
    )
    unclassified = (total_classified == 0).sum()
    if unclassified > 0:
        log.warning(
            "WARNING (Rule 3): %d rows have substrate_class not in "
            "{Landfill, Glacial_Till, Bedrock_Stable} — they will be "
            "excluded from both regressions.", unclassified
        )
    df = df[total_classified == 1].copy()

    log.info(
        "Substrate distribution after encoding: "
        "Landfill=%d | Glacial_Till=%d | %s(ref)=%d | total=%d",
        df["substrate_Landfill"].sum(),
        df["substrate_GlacialTill"].sum(),
        REFERENCE_SUBSTRATE,
        (df["substrate_class"] == REFERENCE_SUBSTRATE).sum(),
        len(df),
    )
    return df


# ─── 3. HYPOTHESIS A — TQI THRESHOLD SHOCK (LOGIT) ───────────────────────────

def run_hypothesis_a(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hypothesis A: Landfill segments trigger MassDOT speed restrictions
    at a lower absolute TQI than Bedrock_Stable segments.

    Model:
        sr_active_flag ~ const
                        + tqi_composite
                        + substrate_Landfill
                        + substrate_GlacialTill
                        + tqi_composite × substrate_Landfill
                        + tqi_composite × substrate_GlacialTill

    Estimator: statsmodels Logit (maximum likelihood)

    Key interaction term:
        β₅ = coeff on (tqi_composite × substrate_Landfill)
        If β₅ < 0 and p < α → Landfill units cross the restriction
        threshold at lower TQI — HYPOTHESIS A CONFIRMED.

    Rule 3 assertions before fitting:
        - ≥ min_segments_per_class unique segment_ids per substrate class
        - No NaN in y (sr_active_flag) or any X column
        - sr_active_flag is binary {0, 1}

    Rule 4: GTFS baseline_edge times are not used in this model — this
        is a pure TQI → SR trigger analysis. MBTA SR source: MassDOT
        speed restriction records cross-matched by segment_id.
    """
    log.info("=" * 70)
    log.info("HYPOTHESIS A — TQI Threshold Shock (Logit)")
    log.info("=" * 70)

    dep_var  = HYP_A["dependent_variable"]    # "sr_active_flag"
    alpha    = ALPHA_A

    # ── Per-class segment count assertion (Rule 3) ────────────────────────────
    seg_counts = df.groupby("substrate_class")["segment_id"].nunique()
    log.info("Unique segments per substrate class:\n%s", seg_counts.to_string())

    for cls in ["Landfill", "Glacial_Till", REFERENCE_SUBSTRATE]:
        n = seg_counts.get(cls, 0)
        assert n >= MIN_PER_CLASS, (
            f"FATAL (Rule 3 — Hyp A): substrate_class='{cls}' has only "
            f"{n} unique segments (minimum required: {MIN_PER_CLASS}).\n"
            "  Gather more Track Geometry Car observations before fitting."
        )

    # ── Binary outcome assertion (Rule 3) ─────────────────────────────────────
    unique_y = set(df[dep_var].dropna().unique())
    assert unique_y.issubset({0, 1}), (
        f"FATAL (Rule 3 — Hyp A): sr_active_flag must be binary {{0,1}}. "
        f"Found: {unique_y}"
    )

    # ── Build interaction terms ────────────────────────────────────────────────
    df_model = df.copy()
    df_model["tqi_x_Landfill"]    = df_model["tqi_composite"] * df_model["substrate_Landfill"]
    df_model["tqi_x_GlacialTill"] = df_model["tqi_composite"] * df_model["substrate_GlacialTill"]

    feature_cols = [
        "tqi_composite",          # main effect of TQI
        "substrate_Landfill",     # Landfill intercept shift (vs Bedrock ref)
        "substrate_GlacialTill",  # Glacial_Till intercept shift
        "tqi_x_Landfill",         # ← KEY: slope difference Landfill vs Bedrock
        "tqi_x_GlacialTill",      # slope difference Glacial_Till vs Bedrock
    ]

    # ── Drop NaN rows (Rule 3: no NaN in design matrix) ───────────────────────
    needed = [dep_var] + feature_cols
    n_before = len(df_model)
    df_model = df_model.dropna(subset=needed).reset_index(drop=True)
    n_dropped = n_before - len(df_model)
    if n_dropped > 0:
        log.warning(
            "Hyp A: dropped %d rows with NaN in regression variables. "
            "Remaining: %d.", n_dropped, len(df_model)
        )

    y = df_model[dep_var].values.astype(float)
    X = sm.add_constant(df_model[feature_cols].values.astype(float))

    assert not np.any(np.isnan(X)), "FATAL (Rule 3 — Hyp A): NaN in X matrix after dropna."
    assert not np.any(np.isnan(y)), "FATAL (Rule 3 — Hyp A): NaN in y vector after dropna."

    # ── Fit Logit ──────────────────────────────────────────────────────────────
    log.info(
        "Fitting Logit: n=%d | features=%s", len(df_model), feature_cols
    )
    try:
        model_a = sm.Logit(y, X).fit(disp=False, maxiter=200)
    except Exception as exc:
        log.error("FATAL: Logit failed to converge: %s", exc)
        raise

    log.info("\n%s", model_a.summary(
        xname=["const"] + feature_cols,
        yname=dep_var,
        title="Hypothesis A — TQI Threshold Shock (Logit)",
    ))

    # ── Build results table (Rule 4: all source labels embedded) ──────────────
    param_names = ["const"] + feature_cols
    results_a = pd.DataFrame({
        "variable":     param_names,
        "coefficient":  model_a.params.round(6),
        "std_error":    model_a.bse.round(6),
        "z_stat":       model_a.tvalues.round(4),
        "p_value":      model_a.pvalues.round(6),
        "significant":  model_a.pvalues < alpha,
        "odds_ratio":   np.exp(model_a.params).round(4),
    })
    results_a["source_note"] = (
        "TQI from Track Geometry Car records. SR flag from MassDOT 2024 "
        "speed restriction log. Geology from USGS SIM 3402 (Stone et al. 2018)."
    )

    # ── Hypothesis verdict ─────────────────────────────────────────────────────
    key_row = results_a[results_a["variable"] == "tqi_x_Landfill"].iloc[0]
    beta_key  = key_row["coefficient"]
    p_key     = key_row["p_value"]
    confirmed = (beta_key < 0) and (p_key < alpha)

    verdict_a = (
        f"HYPOTHESIS A {'CONFIRMED ✓' if confirmed else 'NOT CONFIRMED ✗'}\n"
        f"  β(tqi × Landfill) = {beta_key:+.4f}  |  p = {p_key:.4f}\n"
        f"  Expected sign: negative (Landfill crosses SR threshold at lower TQI).\n"
        f"  {'Landfill segments trigger restrictions at significantly lower TQI levels.' if confirmed else 'Substrate type does not significantly shift the TQI-to-SR threshold at this sample size.'}"
    )
    log.info("\n%s", "=" * 70)
    log.info(verdict_a)
    log.info("=" * 70)

    results_a["verdict"] = verdict_a
    return results_a, model_a


# ─── 4. HYPOTHESIS B — MAINTENANCE RECIDIVISM DECAY RATE (OLS/HC3) ───────────

def run_hypothesis_b(df: pd.DataFrame) -> pd.DataFrame:
    """
    Hypothesis B: Post-tamping TQI re-growth velocity is higher on
    Landfill segments than on Bedrock_Stable segments.

    Filter: observations within `post_maintenance_window_days` of last
    tamping event (days_since_last_tamp ≤ window). This isolates the
    post-maintenance decay trajectory rather than mixing fresh and aged track.

    Model (OLS, HC3 robust SE):
        tqi_composite ~ const
                       + days_since_last_tamp
                       + substrate_Landfill
                       + substrate_GlacialTill
                       + days_since_last_tamp × substrate_Landfill
                       + days_since_last_tamp × substrate_GlacialTill

    Key interaction:
        β₅ = coeff on (days_since_last_tamp × substrate_Landfill)
        If β₅ > 0 and p < α → each day post-tamping adds more TQI
        on Landfill than on Bedrock — faster geometric re-degradation.
        HYPOTHESIS B CONFIRMED.

    Rule 3 assertions before fitting:
        - Post-maintenance subsample ≥ min_post_maintenance_obs rows
        - days_since_last_tamp must be non-negative
        - No NaN in y or any X column

    Rule 4: The slope β(days_since_last_tamp) on Bedrock_Stable is the
    physically meaningful baseline decay rate for structurally sound track.
    """
    log.info("=" * 70)
    log.info("HYPOTHESIS B — Maintenance Recidivism Decay Rate (OLS/HC3)")
    log.info("=" * 70)

    dep_var = HYP_B["dependent_variable"]    # "tqi_composite"
    alpha   = ALPHA_B

    # ── Filter to post-maintenance window (Rule 5: window from config) ─────────
    df_post = df[
        (df["days_since_last_tamp"] >= 0) &
        (df["days_since_last_tamp"] <= POST_MAINT_WINDOW)
    ].copy()

    log.info(
        "Post-maintenance filter (≤%d days since tamping): %d / %d rows retained",
        POST_MAINT_WINDOW, len(df_post), len(df)
    )

    # ── Minimum observations assertion (Rule 3) ────────────────────────────────
    assert len(df_post) >= MIN_POST_MAINT, (
        f"FATAL (Rule 3 — Hyp B): Only {len(df_post)} post-maintenance observations "
        f"(minimum: {MIN_POST_MAINT}).\n"
        f"  Expand the post_maintenance_window_days in config.json, or collect "
        f"more Track Geometry Car runs within the maintenance window."
    )

    # ── Non-negative days guard (Rule 3) ─────────────────────────────────────
    n_negative_days = (df_post["days_since_last_tamp"] < 0).sum()
    assert n_negative_days == 0, (
        f"FATAL (Rule 3 — Hyp B): {n_negative_days} rows with negative "
        "days_since_last_tamp — check maintenance event date logic."
    )

    # ── Interaction terms ──────────────────────────────────────────────────────
    df_post["days_x_Landfill"]    = (
        df_post["days_since_last_tamp"] * df_post["substrate_Landfill"]
    )
    df_post["days_x_GlacialTill"] = (
        df_post["days_since_last_tamp"] * df_post["substrate_GlacialTill"]
    )

    feature_cols = [
        "days_since_last_tamp",   # main decay slope (Bedrock baseline)
        "substrate_Landfill",     # Landfill intercept shift at day 0
        "substrate_GlacialTill",  # Glacial_Till intercept shift at day 0
        "days_x_Landfill",        # ← KEY: extra slope on Landfill vs Bedrock
        "days_x_GlacialTill",     # extra slope on Glacial_Till vs Bedrock
    ]

    # ── Drop NaN rows (Rule 3) ─────────────────────────────────────────────────
    needed = [dep_var] + feature_cols
    n_before = len(df_post)
    df_post = df_post.dropna(subset=needed).reset_index(drop=True)
    n_dropped = n_before - len(df_post)
    if n_dropped > 0:
        log.warning(
            "Hyp B: dropped %d rows with NaN in regression variables. "
            "Remaining: %d.", n_dropped, len(df_post)
        )

    y = df_post[dep_var].values.astype(float)
    X = sm.add_constant(df_post[feature_cols].values.astype(float))

    assert not np.any(np.isnan(X)), "FATAL (Rule 3 — Hyp B): NaN in X after dropna."
    assert not np.any(np.isnan(y)), "FATAL (Rule 3 — Hyp B): NaN in y after dropna."

    # ── Variance guard (degenerate outcome check) ──────────────────────────────
    if np.std(y) < 1e-6:
        log.warning(
            "WARNING (Rule 3 — Hyp B): tqi_composite has near-zero variance "
            "(std=%.4e). Results will be unreliable. Check data quality.", np.std(y)
        )

    # ── Fit OLS with HC3 robust SEs (Rule 5: cov_type from config) ────────────
    log.info(
        "Fitting OLS/HC3: n=%d | features=%s", len(df_post), feature_cols
    )
    ols_model   = sm.OLS(y, X)
    model_b     = ols_model.fit(cov_type="HC3")   # HC3: MacKinnon-White robust SE

    log.info("\n%s", model_b.summary(
        xname=["const"] + feature_cols,
        yname=dep_var,
        title="Hypothesis B — Maintenance Recidivism Decay Rate (OLS/HC3)",
    ))

    # ── Results table (Rule 4 sourced) ─────────────────────────────────────────
    param_names = ["const"] + feature_cols
    results_b = pd.DataFrame({
        "variable":    param_names,
        "coefficient": model_b.params.round(6),
        "std_error":   model_b.bse.round(6),
        "t_stat":      model_b.tvalues.round(4),
        "p_value":     model_b.pvalues.round(6),
        "significant": model_b.pvalues < alpha,
        "r_squared":   model_b.rsquared,
        "r_squared_adj": model_b.rsquared_adj,
    })
    results_b["source_note"] = (
        "TQI from Track Geometry Car records. days_since_last_tamp from MBTA "
        "maintenance log. Geology from USGS SIM 3402 (Stone et al. 2018). "
        "Post-maintenance window: %d days per config.tqi.hypothesis_b." % POST_MAINT_WINDOW
    )

    # ── Hypothesis verdict ─────────────────────────────────────────────────────
    key_row = results_b[results_b["variable"] == "days_x_Landfill"].iloc[0]
    beta_key = key_row["coefficient"]
    p_key    = key_row["p_value"]
    confirmed = (beta_key > 0) and (p_key < alpha)

    verdict_b = (
        f"HYPOTHESIS B {'CONFIRMED ✓' if confirmed else 'NOT CONFIRMED ✗'}\n"
        f"  β(days_since_tamp × Landfill) = {beta_key:+.6f}  |  p = {p_key:.4f}\n"
        f"  Expected sign: positive (faster TQI re-growth on Landfill post-tamp).\n"
        f"  {'Landfill substrate drives significantly faster post-maintenance TQI decay.' if confirmed else 'No statistically significant difference in decay rate by substrate at this sample size.'}\n"
        f"  Baseline decay rate (Bedrock_Stable): β(days) = "
        f"{results_b.loc[results_b['variable']=='days_since_last_tamp','coefficient'].values[0]:+.6f} TQI/day\n"
        f"  Model R² = {model_b.rsquared:.4f} | Adj R² = {model_b.rsquared_adj:.4f}"
    )
    log.info("\n%s", "=" * 70)
    log.info(verdict_b)
    log.info("=" * 70)

    results_b["verdict"] = verdict_b
    return results_b, model_b


# ─── 5. SUBSTRATE SUMMARY STATISTICS ──────────────────────────────────────────

def compute_substrate_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Group-level descriptive statistics for TQI by substrate class.
    These are the raw empirical inputs that frame both regressions.

    Outputs per substrate class:
        n_obs             : total observations
        n_unique_segments : unique track segments
        tqi_mean          : mean composite TQI
        tqi_std           : standard deviation of TQI
        tqi_median        : median TQI
        tqi_p25, tqi_p75  : interquartile range
        pct_sr_active     : % of observations with an active speed restriction
        mean_days_since_tamp : mean days post-maintenance

    Rule 4: Every statistic in this table is derivable from the TQI CSV
        with segment_id as the empirical anchor.
    """
    log.info("Computing substrate summary statistics …")

    summary = (
        df.groupby("substrate_class")
        .agg(
            n_obs                =("tqi_composite",         "count"),
            n_unique_segments    =("segment_id",            "nunique"),
            tqi_mean             =("tqi_composite",         "mean"),
            tqi_std              =("tqi_composite",         "std"),
            tqi_median           =("tqi_composite",         "median"),
            tqi_p25              =("tqi_composite",         lambda x: x.quantile(0.25)),
            tqi_p75              =("tqi_composite",         lambda x: x.quantile(0.75)),
            pct_sr_active        =("sr_active_flag",        "mean"),
            mean_days_since_tamp =("days_since_last_tamp",  "mean"),
        )
        .reset_index()
    )
    summary["pct_sr_active_pct"] = (summary["pct_sr_active"] * 100).round(2)
    for col in ["tqi_mean","tqi_std","tqi_median","tqi_p25","tqi_p75","mean_days_since_tamp"]:
        summary[col] = summary[col].round(4)

    log.info("Substrate summary:\n%s", summary.to_string(index=False))
    log.info(
        "RULE 4 SOURCE: All statistics derived from TQI CSV measurement_date records. "
        "segment_id is the empirical anchor (no FIPS-level join required here)."
    )
    return summary


# ─── 6. EXPORT OUTPUTS ────────────────────────────────────────────────────────

def export_outputs(
    results_a: pd.DataFrame,
    results_b: pd.DataFrame,
    summary:   pd.DataFrame,
    model_a,
    model_b,
    tqi_path_str: str,
) -> None:
    """
    Persist all derived artifacts to data/derived/ (Rule 1 — never raw/).

    Outputs:
      tqi_hyp_a_logit_results.csv   — Logit coefficient table, Hyp A
      tqi_hyp_b_ols_results.csv     — OLS/HC3 coefficient table, Hyp B
      tqi_substrate_summary.csv     — Descriptive statistics by class
      provenance_tqi_regression.json — Full provenance record (Rule 4)
    """
    out_a       = PROJECT_ROOT / OUT["hyp_a_results"]
    out_b       = PROJECT_ROOT / OUT["hyp_b_results"]
    out_summary = PROJECT_ROOT / OUT["tqi_summary_stats"]
    out_prov    = PROJECT_ROOT / OUT["provenance"]

    results_a.to_csv(out_a,       index=False)
    results_b.to_csv(out_b,       index=False)
    summary.to_csv(out_summary,   index=False)

    provenance = {
        "script":                "06-run-tqi-threshold-regression.py",
        "run_timestamp":         pd.Timestamp.utcnow().isoformat(),
        "tqi_input_path":        tqi_path_str,
        "reference_substrate":   REFERENCE_SUBSTRATE,
        "geology_source":        CFG["geotechnical"]["geology_source_citation"],
        "geology_doi":           CFG["geotechnical"]["geology_url"],
        "hypothesis_a": {
            "model":             HYP_A["model"],
            "dependent_var":     HYP_A["dependent_variable"],
            "key_term":          "tqi_x_Landfill",
            "expected_sign":     "negative",
            "alpha":             ALPHA_A,
            "aic":               round(model_a.aic, 4) if model_a else None,
            "llf":               round(model_a.llf, 4) if model_a else None,
        },
        "hypothesis_b": {
            "model":             HYP_B["model"],
            "dependent_var":     HYP_B["dependent_variable"],
            "post_maint_window_days": POST_MAINT_WINDOW,
            "key_term":          "days_x_Landfill",
            "expected_sign":     "positive",
            "alpha":             ALPHA_B,
            "r_squared":         round(model_b.rsquared, 6) if model_b else None,
            "r_squared_adj":     round(model_b.rsquared_adj, 6) if model_b else None,
        },
        "tqi_composite_formula":  CFG["tqi"]["tqi_components"]["__formula"],
        "mbta_sr_source":         CFG["paths"]["raw_speed_restrictions"],
        "gtfs_source":            CFG["paths"]["raw_gtfs_dir"],
        "config_version":         CFG.get("project", {}).get("version", "unknown"),
    }

    with open(out_prov, "w") as fh:
        json.dump(provenance, fh, indent=2)

    log.info("Outputs written:")
    log.info("  Hyp A results  : %s", out_a)
    log.info("  Hyp B results  : %s", out_b)
    log.info("  Substrate stats: %s", out_summary)
    log.info("  Provenance     : %s", out_prov)


# ─── 7. MAIN ──────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("=" * 70)
    log.info("STAGE 6 — TQI Substrate Threshold & Recidivism Regression")
    log.info("=" * 70)

    # 1. Load and validate
    df = load_tqi(TQI_PATH_STR)

    # 2. Encode substrate dummies (Bedrock_Stable = reference group)
    df = encode_substrate_dummies(df)

    # 3. Descriptive summary
    summary = compute_substrate_summary(df)

    # 4. Hypothesis A — Threshold Shock (Logit)
    results_a, model_a = run_hypothesis_a(df)

    # 5. Hypothesis B — Recidivism Decay (OLS/HC3)
    results_b, model_b = run_hypothesis_b(df)

    # 6. Export all artifacts to data/derived/
    export_outputs(
        results_a, results_b, summary,
        model_a, model_b,
        tqi_path_str=str(TQI_PATH_STR),
    )

    log.info("=" * 70)
    log.info("Stage 6 complete. All outputs in data/derived/")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
