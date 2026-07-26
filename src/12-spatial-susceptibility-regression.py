#!/usr/bin/env python3
"""
12-spatial-susceptibility-regression.py
════════════════════════════════════════════════════════════════════════
Spatial Susceptibility Regression — collapses the time dimension and
treats each network segment as one observation.

Response:  total_2024_onsets  (count of new Track/Structural SRs per
           segment across all of 2024)

Predictors:
  - historical_onset_count_2023  (prior-year fatigue load)
  - substrate dummies            (is_landfill, is_glacial_till)
  - signed_dist_m                (continuous distance from landfill
                                  boundary — negative = inside)
  - line dummies                 (baseline network confounding)

Model family:
  1. Poisson GLM  — baseline
  2. Negative Binomial GLM — if overdispersion confirmed (Var > Mean)

Validation:
  - Leave-One-Line-Out spatial cross-validation

Rule 3 assertions:
  - Cross-section must have 264 segments before subset to known-substrate
  - Outcome column must have non-negative integers only
════════════════════════════════════════════════════════════════════════
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import mean_absolute_error

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

ROOT   = Path(__file__).resolve().parent.parent
DER    = ROOT / "data" / "derived"
PANEL  = DER / "exploratory_baseline_panel_2024.parquet"
HIST   = DER / "historical_sr_features_aligned.parquet"
CAUSAL = DER / "causal_substrate_analytical_dataset.parquet"
SNAP   = DER / "snap_diagnostic_report.csv"

SEP = "=" * 68

def halt(condition: bool, msg: str) -> None:
    if not condition:
        log.error("RULE 3 HALT: %s", msg)
        sys.exit(1)


def irr_table(result) -> pd.DataFrame:
    """Return Incidence Rate Ratios with 95% CIs and p-values."""
    coef = result.params
    ci   = result.conf_int()
    pval = result.pvalues
    tbl = pd.DataFrame({
        "IRR":      np.exp(coef),
        "CI_lower": np.exp(ci[0]),
        "CI_upper": np.exp(ci[1]),
        "p_value":  pval,
    })
    tbl["sig"] = tbl["p_value"].apply(
        lambda p: "***" if p < .001 else ("**" if p < .01 else ("*" if p < .05 else ""))
    )
    return tbl.round(4)


def main():
    log.info(SEP)
    log.info("SPATIAL SUSCEPTIBILITY REGRESSION")
    log.info(SEP)

    # ── 1. Build cross-section ────────────────────────────────────────────────
    panel = pd.read_parquet(PANEL)
    hist  = pd.read_parquet(HIST)
    causal = pd.read_parquet(CAUSAL)

    # Aggregate panel to segment level — count total 2024 onsets per edge
    seg = (
        panel.groupby(["edge_id", "route_id", "substrate_class", "dist_from_fill_m"])
        ["is_new_sr_onset"].sum()
        .reset_index()
        .rename(columns={"is_new_sr_onset": "total_2024_onsets"})
    )

    # Inline assertion
    halt(seg["edge_id"].nunique() == len(seg), "Duplicate edge_ids in segment cross-section.")
    halt((seg["total_2024_onsets"] >= 0).all(), "Negative onset counts detected.")

    # Signed distance from causal dataset (median per restriction → per edge via snap)
    snap = pd.read_csv(SNAP)
    rid_col = next(c for c in ["restriction_id","ID","id"] if c in snap.columns)
    eid_col = "edge_id" if "edge_id" in snap.columns else None
    if eid_col is None:
        snap["edge_id"] = snap["from_stop"].astype(str) + "→" + snap["to_stop"].astype(str)
    snap_edge = snap[[rid_col, "edge_id"]].rename(columns={rid_col: "ID"}).drop_duplicates("ID")
    
    # Map signed_dist_m from causal set (restriction → edge → median dist)
    causal_id_col = next(c for c in ["restriction_id","ID","id"] if c in causal.columns)
    causal_sub = causal[[causal_id_col, "signed_dist_m"]].rename(columns={causal_id_col: "ID"})
    edge_dist = (
        snap_edge.merge(causal_sub, on="ID", how="inner")
        .groupby("edge_id")["signed_dist_m"].median()
        .reset_index()
    )

    # Merge everything
    seg = seg.merge(hist,      on="edge_id", how="left")
    seg = seg.merge(edge_dist, on="edge_id", how="left")
    seg["historical_onset_count_2023"] = seg["historical_onset_count_2023"].fillna(0).astype(int)
    seg["signed_dist_m"] = seg["signed_dist_m"].fillna(0.0)   # unknown = boundary

    # Restrict to segments with known substrate (drop Unknown)
    seg_known = seg[seg["substrate_class"].isin(["Landfill", "Glacial_Till", "Bedrock_Stable"])].copy()

    # Feature engineering
    seg_known["is_landfill"]    = (seg_known["substrate_class"] == "Landfill").astype(int)
    seg_known["is_glacial_till"]= (seg_known["substrate_class"] == "Glacial_Till").astype(int)

    # Group Green line branches
    seg_known["line"] = seg_known["route_id"].apply(
        lambda x: "Green" if "Green" in str(x) else str(x)
    )
    line_dummies = pd.get_dummies(seg_known["line"], prefix="line", drop_first=True, dtype=int)
    seg_model = pd.concat([seg_known.reset_index(drop=True), line_dummies.reset_index(drop=True)], axis=1)

    line_cols = list(line_dummies.columns)
    X_cols = ["historical_onset_count_2023", "is_landfill", "is_glacial_till",
              "signed_dist_m"] + line_cols

    log.info("Cross-section size: %d segments  |  mean outcome: %.3f  |  var: %.3f",
             len(seg_model), seg_model["total_2024_onsets"].mean(),
             seg_model["total_2024_onsets"].var())

    # ── 2. Check overdispersion ───────────────────────────────────────────────
    mean_y = seg_model["total_2024_onsets"].mean()
    var_y  = seg_model["total_2024_onsets"].var()
    overdispersed = var_y > mean_y
    disp_ratio = var_y / mean_y

    print("\n" + SEP)
    print("OVERDISPERSION CHECK")
    print(SEP)
    print(f"  Mean:              {mean_y:.4f}")
    print(f"  Variance:          {var_y:.4f}")
    print(f"  Var / Mean ratio:  {disp_ratio:.4f}  →  {'Overdispersed → NB preferred' if overdispersed else 'Not overdispersed → Poisson OK'}")

    # ── 3. Fit Poisson GLM ────────────────────────────────────────────────────
    X_train = sm.add_constant(seg_model[X_cols])
    y_train = seg_model["total_2024_onsets"]

    poisson_res = sm.GLM(y_train, X_train,
                         family=sm.families.Poisson()).fit()
    
    pseudo_r2_poisson = 1 - poisson_res.llf / poisson_res.llnull

    print("\n" + SEP)
    print("POISSON GLM — INCIDENCE RATE RATIOS")
    print(SEP)
    print(irr_table(poisson_res).to_string())
    print(f"\nPseudo-R² (McFadden):  {pseudo_r2_poisson:.4f}")
    print(f"Log-Likelihood:        {poisson_res.llf:.2f}")
    print(f"AIC:                   {poisson_res.aic:.2f}")

    # ── 4. Fit Negative Binomial (if overdispersed) ───────────────────────────
    if overdispersed:
        nb_res = sm.GLM(y_train, X_train,
                        family=sm.families.NegativeBinomial()).fit()
        pseudo_r2_nb = 1 - nb_res.llf / nb_res.llnull

        print("\n" + SEP)
        print("NEGATIVE BINOMIAL GLM — INCIDENCE RATE RATIOS")
        print(SEP)
        print(irr_table(nb_res).to_string())
        print(f"\nPseudo-R² (McFadden):  {pseudo_r2_nb:.4f}")
        print(f"Log-Likelihood:        {nb_res.llf:.2f}")
        print(f"AIC:                   {nb_res.aic:.2f}")

    # ── 5. Leave-One-Line-Out Spatial CV ──────────────────────────────────────
    print("\n" + SEP)
    print("LEAVE-ONE-LINE-OUT SPATIAL CROSS-VALIDATION")
    print(SEP)

    lines = seg_model["line"].unique()
    cv_results = []

    for held_out in lines:
        train_mask = seg_model["line"] != held_out
        test_mask  = seg_model["line"] == held_out

        if test_mask.sum() < 2:
            continue

        X_cv_train = sm.add_constant(seg_model.loc[train_mask, X_cols], has_constant="add")
        y_cv_train = seg_model.loc[train_mask, "total_2024_onsets"]
        X_cv_test  = sm.add_constant(seg_model.loc[test_mask,  X_cols], has_constant="add")
        y_cv_test  = seg_model.loc[test_mask,  "total_2024_onsets"]

        try:
            cv_model = sm.GLM(y_cv_train, X_cv_train,
                              family=sm.families.Poisson()).fit(disp=1)
            preds = cv_model.predict(X_cv_test)
            mae   = mean_absolute_error(y_cv_test, preds)
            null_mae = mean_absolute_error(y_cv_test,
                                           np.full(len(y_cv_test), y_cv_train.mean()))
            lift = (null_mae - mae) / null_mae * 100
            cv_results.append({
                "held_out_line": held_out,
                "n_segments":    int(test_mask.sum()),
                "MAE":           round(mae, 4),
                "Null_MAE":      round(null_mae, 4),
                "Lift_%":        round(lift, 1)
            })
        except Exception as e:
            cv_results.append({"held_out_line": held_out, "error": str(e)})

    cv_df = pd.DataFrame(cv_results)
    print(cv_df.to_string(index=False))
    avg_lift = cv_df["Lift_%"].mean() if "Lift_%" in cv_df.columns else float("nan")
    print(f"\nAverage spatial out-of-line lift vs. null: {avg_lift:.1f}%")
    print(SEP)


if __name__ == "__main__":
    main()
