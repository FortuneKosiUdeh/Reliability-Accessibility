#!/usr/bin/env python3
"""
12b-spatial-susceptibility-regression-patched.py
════════════════════════════════════════════════════════════════════════
Patched version of the spatial susceptibility regression:

Patch 1: Drop the single Bedrock_Stable segment to resolve complete
         separation. Reference category = Glacial_Till. The Landfill
         IRR now cleanly reflects Landfill risk vs. Till baseline.

Patch 2: Remove Blue Line from leave-one-line-out CV. Its 12 segments
         form a structurally isolated underwater network with a
         different operational regime; out-of-distribution by design.

Outputs robust (HC3) standard errors to correct for heteroskedasticity
in the small 101-segment cross-section.
════════════════════════════════════════════════════════════════════════
"""
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import mean_absolute_error, mean_squared_error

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


def irr_table(result, cov_type="HC3") -> pd.DataFrame:
    """IRRs with robust CIs and p-values from a re-estimated covariance."""
    # Re-extract robust results if available
    params = result.params
    try:
        bse   = result.bse
        pvals = result.pvalues
        ci    = result.conf_int()
    except Exception:
        bse   = result.bse
        pvals = result.pvalues
        ci    = result.conf_int()

    tbl = pd.DataFrame({
        "IRR":      np.exp(params),
        "CI_lower": np.exp(ci.iloc[:, 0]),
        "CI_upper": np.exp(ci.iloc[:, 1]),
        "p_value":  pvals,
        "log_coef": params,
        "robust_SE": bse,
    })
    tbl["sig"] = tbl["p_value"].apply(
        lambda p: "***" if p < .001 else ("**" if p < .01 else ("*" if p < .05 else "  "))
    )
    return tbl.round(4)


def build_cross_section():
    """Assemble the 102-segment cross-section, then apply Patch 1."""
    panel  = pd.read_parquet(PANEL)
    hist   = pd.read_parquet(HIST)
    causal = pd.read_parquet(CAUSAL)
    snap   = pd.read_csv(SNAP)

    # Aggregate panel → segment level
    seg = (
        panel.groupby(["edge_id", "route_id", "substrate_class", "dist_from_fill_m"])
        ["is_new_sr_onset"].sum()
        .reset_index()
        .rename(columns={"is_new_sr_onset": "total_2024_onsets"})
    )

    # signed_dist_m from causal dataset via snap crosswalk
    rid_col = next(c for c in ["restriction_id","ID","id"] if c in snap.columns)
    if "edge_id" not in snap.columns:
        snap["edge_id"] = snap["from_stop"].astype(str) + "→" + snap["to_stop"].astype(str)
    snap_edge = snap[[rid_col, "edge_id"]].rename(columns={rid_col: "ID"}).drop_duplicates("ID")

    causal_id = next(c for c in ["restriction_id","ID","id"] if c in causal.columns)
    edge_dist = (
        snap_edge
        .merge(causal[[causal_id, "signed_dist_m"]].rename(columns={causal_id: "ID"}), on="ID")
        .groupby("edge_id")["signed_dist_m"].median()
        .reset_index()
    )

    seg = seg.merge(hist,      on="edge_id", how="left")
    seg = seg.merge(edge_dist, on="edge_id", how="left")
    seg["historical_onset_count_2023"] = seg["historical_onset_count_2023"].fillna(0).astype(int)
    seg["signed_dist_m"]               = seg["signed_dist_m"].fillna(0.0)

    # ── PATCH 1: Drop Bedrock_Stable ─────────────────────────────────────────
    n_before = len(seg)
    seg = seg[seg["substrate_class"].isin(["Landfill", "Glacial_Till"])].copy()
    n_after = len(seg)
    log.info("Patch 1 applied: Dropped %d Bedrock_Stable segment(s). Remaining: %d",
             n_before - n_after, n_after)

    halt(n_after > 0, "No segments remain after Bedrock exclusion.")
    halt("Bedrock_Stable" not in seg["substrate_class"].values,
         "Bedrock_Stable still present after drop.")

    # Reference category = Glacial_Till → only create is_landfill
    seg["is_landfill"] = (seg["substrate_class"] == "Landfill").astype(int)

    # Line groups (collapse Green branches)
    seg["line"] = seg["route_id"].apply(
        lambda x: "Green" if "Green" in str(x) else str(x)
    )
    line_dummies = pd.get_dummies(seg["line"], prefix="line", drop_first=True, dtype=int)
    seg = pd.concat([seg.reset_index(drop=True), line_dummies.reset_index(drop=True)], axis=1)

    halt((seg["total_2024_onsets"] >= 0).all(), "Negative onset counts present.")

    return seg, list(line_dummies.columns)


def main():
    log.info(SEP)
    log.info("PATCHED SPATIAL SUSCEPTIBILITY REGRESSION")
    log.info(SEP)

    seg, line_cols = build_cross_section()

    feature_cols = ["historical_onset_count_2023", "is_landfill",
                    "signed_dist_m"] + line_cols

    X = sm.add_constant(seg[feature_cols])
    y = seg["total_2024_onsets"]

    log.info("Cross-section: %d segments | mean=%.3f | var=%.3f | Var/Mean=%.3f",
             len(seg), y.mean(), y.var(), y.var() / y.mean())

    # ── Full-sample Poisson GLM ───────────────────────────────────────────────
    pois = sm.GLM(y, X, family=sm.families.Poisson()).fit(
        cov_type="HC3"   # robust standard errors
    )
    pseudo_r2 = 1 - pois.llf / pois.llnull

    print("\n" + SEP)
    print("POISSON GLM (Reference = Glacial_Till | Robust HC3 SEs)")
    print(SEP)
    tbl = irr_table(pois)
    print(tbl.to_string())
    print(f"\nPseudo-R² (McFadden):  {pseudo_r2:.4f}")
    print(f"Log-Likelihood:        {pois.llf:.2f}")
    print(f"AIC:                   {pois.aic:.2f}")
    print(f"N segments:            {len(seg)}")

    # Highlight key coefficients
    print("\n--- Key Coefficient Summary ---")
    for feat in ["historical_onset_count_2023", "is_landfill", "signed_dist_m"]:
        if feat in tbl.index:
            r = tbl.loc[feat]
            direction = "↑" if r["IRR"] > 1 else "↓"
            print(f"  {feat:32s}  IRR={r['IRR']:.4f} {direction}  "
                  f"95%CI [{r['CI_lower']:.4f}, {r['CI_upper']:.4f}]  "
                  f"p={r['p_value']:.4f} {r['sig'].strip()}")

    # ── PATCH 2: Leave-One-Line-Out CV (no Blue) ──────────────────────────────
    print("\n" + SEP)
    print("LEAVE-ONE-LINE-OUT SPATIAL CV  (Blue Line excluded — Patch 2)")
    print(SEP)

    cv_lines = [l for l in seg["line"].unique() if l != "Blue"]
    cv_results = []

    for held_out in sorted(cv_lines):
        train_idx = seg["line"] != held_out
        test_idx  = seg["line"] == held_out

        if test_idx.sum() < 2:
            log.warning("Skipping %s — fewer than 2 test segments.", held_out)
            continue

        X_tr = sm.add_constant(seg.loc[train_idx, feature_cols], has_constant="add")
        y_tr = seg.loc[train_idx, "total_2024_onsets"]
        X_te = sm.add_constant(seg.loc[test_idx,  feature_cols], has_constant="add")
        y_te = seg.loc[test_idx,  "total_2024_onsets"]

        try:
            cv_model = sm.GLM(y_tr, X_tr, family=sm.families.Poisson()).fit(disp=1)
            preds     = cv_model.predict(X_te)

            mae      = mean_absolute_error(y_te, preds)
            mse      = mean_squared_error(y_te, preds)
            null_mae = mean_absolute_error(y_te, np.full(len(y_te), y_tr.mean()))
            null_mse = mean_squared_error(y_te,  np.full(len(y_te), y_tr.mean()))
            mae_lift = (null_mae - mae) / null_mae * 100

            cv_results.append({
                "Held-Out Line": held_out,
                "n":             int(test_idx.sum()),
                "MAE":           round(mae, 4),
                "MSE":           round(mse, 4),
                "Null MAE":      round(null_mae, 4),
                "Null MSE":      round(null_mse, 4),
                "MAE Lift %":    round(mae_lift, 1),
            })
        except Exception as e:
            cv_results.append({"Held-Out Line": held_out, "Error": str(e)})

    cv_df = pd.DataFrame(cv_results)
    print(cv_df.to_string(index=False))

    if "MAE Lift %" in cv_df.columns:
        avg_lift = cv_df["MAE Lift %"].mean()
        avg_mae  = cv_df["MAE"].mean()
        avg_mse  = cv_df["MSE"].mean()
        print(f"\nMean out-of-line MAE:       {avg_mae:.4f}")
        print(f"Mean out-of-line MSE:       {avg_mse:.4f}")
        print(f"Mean MAE lift vs. null:     {avg_lift:.1f}%")
    print(SEP)


if __name__ == "__main__":
    main()
