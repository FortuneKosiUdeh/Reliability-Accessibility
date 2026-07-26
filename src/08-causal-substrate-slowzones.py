#!/usr/bin/env python3
"""
08-causal-substrate-slowzones.py
════════════════════════════════════════════════════════════════════════
STANDALONE CAUSAL ANALYSIS
Research Question  : Does land substrate type (Artificial Fill vs. Glacial
                     Till vs. Bedrock) causally increase the probability or
                     intensity of MBTA speed restrictions?

Identification     : Geological substrate was determined by 19th-century
                     tidal geography — exogenous to the transit network.
                     We treat this as a natural experiment.

Estimators (five):
  1. Naive OLS              — descriptive baseline, no causal claim
  2. IPW                    — Hirano, Imbens & Ridder (2003)
  3. AIPW / Doubly Robust   — Robins, Rotnitzky & Zhao (1994), cross-fit
  4. NN Matching + AI bias  — Abadie & Imbens (2006)
  5. Geographic RDD          — Calonico, Cattaneo & Titiunik (2014)

Robustness:
  6. Rosenbaum sensitivity bounds
  7. Placebo permutation test (N=1000)

RULE 3: Assertions halt execution on CRS mismatch, null geometry,
        positivity failure (>20% trimmed).
RULE 4: Every estimate tagged with data source + FIPS/feed reference.
RULE 5: All thresholds in config.json under "causal_analysis".

Outputs → data/derived/:
  causal_substrate_analytical_dataset.parquet
  causal_substrate_results.json
  causal_substrate_balance_table.csv
  causal_substrate_propensity_overlap.png
  causal_substrate_rdd_plot.png
  causal_substrate_placebo_velocity_deficit_mph.png
  causal_substrate_placebo_track_restriction.png
  provenance_causal_substrate.json
════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from pathlib import Path
from typing import Tuple

import geopandas as gpd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import statsmodels.formula.api as smf
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=FutureWarning)

# ─── 0. BOOTSTRAP ────────────────────────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    datefmt="%Y-%m-%dT%H:%M:%S",
)
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_PATH  = PROJECT_ROOT / "config.json"

assert CONFIG_PATH.exists(), f"config.json not found at {CONFIG_PATH}"

with open(CONFIG_PATH) as fh:
    CFG = json.load(fh)

CAUSAL_CFG = CFG.get("causal_analysis", {
    "propensity_trim_lo":  0.05,
    "propensity_trim_hi":  0.95,
    "max_trim_fraction":   0.20,
    "n_permutations":      1000,
    "rdd_kernel":          "triangular",
    "matching_k":          3,
    "geology_crs":         "EPSG:26986",
    "working_crs":         "EPSG:32619",
    "significance_alpha":  0.05,
})

TRIM_LO   = CAUSAL_CFG["propensity_trim_lo"]
TRIM_HI   = CAUSAL_CFG["propensity_trim_hi"]
MAX_TRIM  = CAUSAL_CFG["max_trim_fraction"]
N_PERM    = CAUSAL_CFG["n_permutations"]
MATCH_K   = CAUSAL_CFG["matching_k"]
ALPHA     = CAUSAL_CFG["significance_alpha"]
WORK_CRS  = CAUSAL_CFG["working_crs"]

RAW_SR         = PROJECT_ROOT / CFG["paths"]["raw_speed_restrictions"]
DERIVED_DIR    = PROJECT_ROOT / CFG["paths"]["derived_dir"]
SURFGEO_SHP    = PROJECT_ROOT / CFG["geotechnical"]["surficial_geology_shp"]
SUBSTRATE_LKP  = DERIVED_DIR / "substrate_mapunit_lookup.csv"
FILL_BOUNDARY  = PROJECT_ROOT / "data/shoreline/massgis_official_artificial_fill.geojson"
SR_SNAPPED_GJ  = DERIVED_DIR / "speed_restrictions_snapped.geojson"

DERIVED_DIR = Path(str(DERIVED_DIR))
DERIVED_DIR.mkdir(parents=True, exist_ok=True)

# ─── 1. LOAD AND VALIDATE ────────────────────────────────────────────────────

log.info("=== 1. Data Loading and Validation ===")

sr_raw = pd.read_csv(RAW_SR, low_memory=False)
log.info("Raw SR rows: %d", len(sr_raw))

sr_raw["speed_mph"] = (
    sr_raw["Restriction_Speed_MPH"]
    .str.extract(r"(\d+(?:\.\d+)?)")[0]
    .astype(float)
)

sr_events = (
    sr_raw.sort_values(["ID", "Restriction_Days_Active_On_Calendar_Day"])
    .groupby("ID")
    .agg(
        Line             = ("Line", "first"),
        Speed_MPH        = ("speed_mph", "min"),
        Distance_Miles   = ("Restriction_Distance_Miles", "first"),
        Reason           = ("Restriction_Reason", "first"),
        Days_Active      = ("Restriction_Days_Active_On_Calendar_Day", "max"),
        Date_Reported    = ("Date_Restriction_Reported", "first"),
    )
    .reset_index()
    .rename(columns={"ID": "restriction_id"})
)
log.info("Unique SR events: %d", len(sr_events))

sr_geom = gpd.read_file(SR_SNAPPED_GJ).to_crs(WORK_CRS)

# ASSERTION R3: no null geometries
null_geom = sr_geom.geometry.isna().sum()
assert null_geom == 0, f"FATAL (R3): {null_geom} SR events have null geometry."
log.info("SR geometry valid. CRS: %s", sr_geom.crs)

# ASSERTION R3: CRS match after reproject
assert str(sr_geom.crs.to_epsg()) == WORK_CRS.split(":")[1], "FATAL (R3): CRS mismatch."

sr_geom["restriction_id"] = sr_geom["restriction_id"].astype(str)
sr_events["restriction_id"] = sr_events["restriction_id"].astype(str)
sr = sr_geom.merge(sr_events, on="restriction_id", how="inner")
log.info("Post-merge SR records: %d", len(sr))

log.info("Loading surficial geology shapefile (large — ~30s)...")
geology = gpd.read_file(SURFGEO_SHP).to_crs(WORK_CRS)

# ASSERTION R3: geology CRS after reproject
assert geology.crs.to_epsg() == int(WORK_CRS.split(":")[1]), \
    f"FATAL (R3): geology CRS {geology.crs} != {WORK_CRS}"
log.info("Geology loaded: %d polygons | CRS: %s", len(geology), geology.crs)

substrate_lkp = pd.read_csv(SUBSTRATE_LKP)
geology = geology.merge(substrate_lkp, on="MAPUNIT", how="left")
geology["substrate_class"] = geology["substrate_class"].fillna("Unknown")

fill_boundary = gpd.read_file(FILL_BOUNDARY).to_crs(WORK_CRS)
log.info("Fill boundary: %d polygons | CRS: %s", len(fill_boundary), fill_boundary.crs)

# ─── 2. BUILD ANALYTICAL DATASET ─────────────────────────────────────────────

log.info("=== 2. Spatial Join → Analytical Dataset ===")

sr_sub = gpd.sjoin(
    sr, geology[["substrate_class", "geometry"]],
    how="left", predicate="within"
)

# Drop sjoin artifact column so subsequent sjoins don't collide on 'index_right'
sr_sub = sr_sub.drop(columns=["index_right"], errors="ignore")

# Deduplicate: a point near a polygon boundary can match multiple geology records.
# Keep the first match per restriction_id (all matches share the same substrate
# at that location; duplicates are an artifact of polygon-edge intersections).
sr_sub = sr_sub.drop_duplicates(subset="restriction_id", keep="first").copy()

# Fix points that fall on polygon boundaries (not strictly 'within')
no_sub = sr_sub["substrate_class"].isna()
if no_sub.sum() > 0:
    log.warning("%d SR points not within geology polygon — nearest fallback.", no_sub.sum())
    miss = sr.loc[sr["restriction_id"].isin(sr_sub.loc[no_sub, "restriction_id"])]
    near = gpd.sjoin_nearest(
        miss, geology[["substrate_class","geometry"]],
        how="left", max_distance=500
    ).drop_duplicates(subset="restriction_id", keep="first")
    id_to_sub = near.set_index("restriction_id")["substrate_class"]
    sr_sub.loc[no_sub, "substrate_class"] = sr_sub.loc[no_sub, "restriction_id"].map(id_to_sub).values

log.info("Substrate breakdown:\n%s", sr_sub["substrate_class"].value_counts().to_string())

LINE_MAX = CFG["geotechnical"]["line_max_speeds_mph"]

def line_max_speed(line_str: str) -> float:
    for k, v in LINE_MAX.items():
        if k.split()[0].lower() in str(line_str).lower():
            return float(v)
    return 40.0

sr_sub["line_max_mph"]       = sr_sub["Line"].apply(line_max_speed)
sr_sub["velocity_deficit_mph"] = sr_sub["line_max_mph"] - sr_sub["Speed_MPH"]
sr_sub["track_restriction"]  = (sr_sub["Reason"] == "Track").astype(int)

# ASSERTION R3: velocity deficit >= 0
neg = (sr_sub["velocity_deficit_mph"] < 0).sum()
assert neg == 0, f"FATAL (R3): {neg} SRs have negative velocity deficit."

# RDD running variable: signed distance from fill boundary
# Use vectorized shapely .within() against the dissolved fill polygon — avoids
# any sjoin column-collision issues since no index_right is created.
fill_union = fill_boundary.dissolve()
fill_geom  = fill_union.geometry.values[0]
sr_sub["dist_from_fill_m"] = sr_sub.geometry.distance(fill_geom)
inside = sr_sub.geometry.within(fill_geom)   # boolean Series; True = inside fill
sr_sub["signed_dist_m"] = np.where(inside.values, -sr_sub["dist_from_fill_m"],
                                    sr_sub["dist_from_fill_m"])
log.info("SR events inside fill polygon: %d / %d", inside.sum(), len(inside))

sr_sub = sr_sub[sr_sub["substrate_class"] != "Unknown"].copy()

ADS = sr_sub[[
    "restriction_id","Line","Speed_MPH","velocity_deficit_mph","Distance_Miles",
    "Days_Active","Reason","track_restriction","substrate_class",
    "signed_dist_m","dist_from_fill_m","line_max_mph","geometry",
]].copy()

ADS["D"]          = (ADS["substrate_class"] == "Landfill").astype(int)
ADS["line_red"]   = (ADS["Line"] == "Red Line").astype(int)
ADS["line_orange"]= (ADS["Line"] == "Orange Line").astype(int)
ADS["line_blue"]  = (ADS["Line"] == "Blue Line").astype(int)
ADS["log_dist"]   = np.log1p(ADS["Distance_Miles"].fillna(0))

ads_path = DERIVED_DIR / "causal_substrate_analytical_dataset.parquet"
ADS.drop(columns="geometry").to_parquet(ads_path, index=False)
log.info("Analytical dataset: N=%d | saved %s", len(ADS), ads_path)

n_fill   = int(ADS["D"].sum())
n_ctrl   = int((ADS["D"]==0).sum())
log.info("Treatment (Landfill): n=%d | Control: n=%d", n_fill, n_ctrl)

# ─── 3. DESCRIPTIVE / BALANCE TABLE ──────────────────────────────────────────

log.info("=== 3. Raw Balance Table ===")

outcomes   = ["velocity_deficit_mph","Days_Active","track_restriction"]
covariates = ["line_red","line_orange","line_blue","Distance_Miles"]

def balance_row(col, data, treat_col="D"):
    g1 = data.loc[data[treat_col]==1, col].dropna()
    g0 = data.loc[data[treat_col]==0, col].dropna()
    diff = g1.mean() - g0.mean()
    pooled_sd = np.sqrt((g1.var() + g0.var()) / 2)
    smd = diff / pooled_sd if pooled_sd > 0 else np.nan
    t, p = stats.ttest_ind(g1, g0, equal_var=False)
    return {"variable":col,"mean_fill":g1.mean(),"mean_nonfill":g0.mean(),
            "raw_diff":diff,"SMD":smd,"t_stat":t,"p_value":p}

bal_raw = pd.DataFrame([balance_row(c, ADS) for c in covariates+outcomes])
log.info("\n%s", bal_raw.to_string(index=False))

results_store = {}

# ─── 4. PROPENSITY SCORE ─────────────────────────────────────────────────────

log.info("=== 4. Propensity Score Estimation ===")

X_cols  = ["line_red","line_orange","line_blue","log_dist"]
X       = ADS[X_cols].values
D_all   = ADS["D"].values
scaler  = StandardScaler()
X_sc    = scaler.fit_transform(X)

ps_mod  = LogisticRegression(max_iter=500, random_state=42)
ps_mod.fit(X_sc, D_all)
e_hat   = ps_mod.predict_proba(X_sc)[:, 1]
ADS["ps"] = e_hat

log.info("PS range: [%.4f, %.4f]", e_hat.min(), e_hat.max())
log.info("PS coeff: %s", dict(zip(X_cols, ps_mod.coef_[0].round(4))))

trim_mask     = (ADS["ps"] >= TRIM_LO) & (ADS["ps"] <= TRIM_HI)
trim_fraction = (~trim_mask).mean()
log.info("Trimmed %.1f%% for poor overlap.", trim_fraction*100)

# ASSERTION R3: positivity not severely violated
assert trim_fraction <= MAX_TRIM, (
    f"FATAL (R3): {trim_fraction:.1%} trimmed — positivity violated. "
    f"Threshold: {MAX_TRIM:.1%}"
)

ADS_t = ADS[trim_mask].copy()
log.info("Post-trim N: %d", len(ADS_t))

# Overlap plot
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
for ax, label, mask in zip(axes,
    ["Before Trimming","After Trimming (Common Support)"],
    [np.ones(len(ADS),dtype=bool), trim_mask]):
    d = ADS[mask]
    ax.hist(d.loc[d["D"]==1,"ps"], bins=20, alpha=0.6, color="#e07b39", label="Landfill (D=1)")
    ax.hist(d.loc[d["D"]==0,"ps"], bins=20, alpha=0.6, color="#3a7abf", label="Non-Landfill (D=0)")
    ax.set_xlabel("Propensity Score  P(D=1|X)")
    ax.set_ylabel("Count")
    ax.set_title(label)
    ax.legend()
    ax.axvline(TRIM_LO, color="red", ls="--", lw=0.8, alpha=0.7)
    ax.axvline(TRIM_HI, color="red", ls="--", lw=0.8, alpha=0.7)
plt.tight_layout()
overlap_path = DERIVED_DIR / "causal_substrate_propensity_overlap.png"
plt.savefig(overlap_path, dpi=150, bbox_inches="tight")
plt.close()
log.info("Overlap plot: %s", overlap_path)

# ─── 5. ESTIMATOR 1: NAIVE OLS ───────────────────────────────────────────────

log.info("=== 5. Naive OLS (descriptive) ===")

for out in outcomes:
    m = smf.ols(f"{out} ~ D + line_red + line_orange + line_blue + log_dist",
                data=ADS_t).fit(cov_type="HC3")
    c,se,p = m.params["D"], m.bse["D"], m.pvalues["D"]
    lo,hi  = m.conf_int().loc["D"]
    log.info("OLS [%s]: β=%.4f SE=%.4f p=%.4f CI=[%.4f,%.4f]", out,c,se,p,lo,hi)
    results_store[f"ols_{out}"] = {"estimator":"OLS_HC3","outcome":out,
        "estimate":c,"se":se,"p_value":p,"ci_lo":lo,"ci_hi":hi,
        "n":int(m.nobs),"note":"Descriptive only"}

# ─── 6. ESTIMATOR 2: IPW ─────────────────────────────────────────────────────
# Hirano, Imbens & Ridder (2003) — Econometrica 71(4):1161-1189
# ATE via stabilized Horvitz-Thompson weights

log.info("=== 6. IPW Estimator (Hirano, Imbens & Ridder 2003) ===")

e_t  = ADS_t["ps"].values
D_t  = ADS_t["D"].values
w    = np.where(D_t==1, 1/e_t, 1/(1-e_t))
ADS_t = ADS_t.copy()
ADS_t["w_ipw"] = w

for out in outcomes:
    Y    = ADS_t[out].values.astype(float)
    mu1  = np.average(Y[D_t==1], weights=w[D_t==1])
    mu0  = np.average(Y[D_t==0], weights=w[D_t==0])
    tau  = mu1 - mu0
    # SE via weighted regression
    m    = smf.wls(f"{out} ~ D + line_red + line_orange + line_blue",
                   data=ADS_t, weights=ADS_t["w_ipw"]).fit(cov_type="HC3")
    se   = m.bse["D"]
    ci_lo, ci_hi = tau - 1.96*se, tau + 1.96*se
    p    = 2*(1 - stats.norm.cdf(abs(tau/se)))
    log.info("IPW [%s]: τ=%.4f SE=%.4f p=%.4f CI=[%.4f,%.4f] E[Y1]=%.4f E[Y0]=%.4f",
             out,tau,se,p,ci_lo,ci_hi,mu1,mu0)
    results_store[f"ipw_{out}"] = {"estimator":"IPW_stabilized","outcome":out,
        "estimate":tau,"se":se,"p_value":p,"ci_lo":ci_lo,"ci_hi":ci_hi,
        "mu1":mu1,"mu0":mu0,"n":int(len(ADS_t)),
        "ref":"Hirano_Imbens_Ridder_2003_Econometrica_71_4"}

# ─── 7. ESTIMATOR 3: DOUBLY ROBUST AIPW (cross-fit) ─────────────────────────
# Robins, Rotnitzky & Zhao (1994) — JASA 89(427):846-866
# Consistent if EITHER propensity or outcome model is correct.
# Leave-one-out cross-fitting to remove regularization bias.
#
# τ_AIPW = (1/n) Σ [μ̂₁(X) - μ̂₀(X)
#                   + D/ê(X) * (Y - μ̂₁(X))
#                   - (1-D)/(1-ê(X)) * (Y - μ̂₀(X)) ]

log.info("=== 7. AIPW / Doubly Robust Estimator (Robins et al. 1994) ===")

X_reg = ADS_t[["line_red","line_orange","line_blue","log_dist"]].values

def aipw(Y, D, e, X_r):
    """AIPW with leave-one-out cross-fitting. Uses sklearn LR to avoid
    statsmodels add_constant ambiguity on single-row prediction."""
    from sklearn.linear_model import LinearRegression as _LR
    n   = len(Y)
    psi = np.zeros(n)
    for i in range(n):
        tr = np.ones(n, bool); tr[i] = False
        t1 = tr & (D==1); t0 = tr & (D==0)
        # Fall back to full-sample model if leave-one-out empties a class
        idx0 = t0 if t0.sum()>=2 else (D==0)
        idx1 = t1 if t1.sum()>=2 else (D==1)
        m0 = _LR().fit(X_r[idx0], Y[idx0])
        m1 = _LR().fit(X_r[idx1], Y[idx1])
        xi    = X_r[i:i+1]           # shape (1, n_features) — always works
        mu0_i = m0.predict(xi)[0]
        mu1_i = m1.predict(xi)[0]
        psi[i] = ((mu1_i - mu0_i)
                  + D[i]/max(e[i],1e-8) * (Y[i]-mu1_i)
                  - (1-D[i])/max(1-e[i],1e-8) * (Y[i]-mu0_i))
    tau = psi.mean()
    se  = psi.std(ddof=1)/np.sqrt(n)
    z   = tau/se if se>0 else 0.
    return tau, se, 2*(1-stats.norm.cdf(abs(z)))

log.info("Running AIPW LOO cross-fit (N=%d)...", len(ADS_t))
for out in outcomes:
    Y_t = ADS_t[out].values.astype(float)
    tau, se, p = aipw(Y_t, D_t, e_t, X_reg)
    ci_lo, ci_hi = tau-1.96*se, tau+1.96*se
    log.info("AIPW [%s]: τ=%.4f SE=%.4f p=%.4f CI=[%.4f,%.4f]", out,tau,se,p,ci_lo,ci_hi)
    results_store[f"aipw_{out}"] = {"estimator":"AIPW_crossfit","outcome":out,
        "estimate":tau,"se":se,"p_value":p,"ci_lo":ci_lo,"ci_hi":ci_hi,
        "n":int(len(ADS_t)),"ref":"Robins_Rotnitzky_Zhao_1994_JASA_89_427"}

# ─── 8. ESTIMATOR 4: NN MATCHING + ABADIE-IMBENS BIAS CORRECTION ─────────────
# Abadie & Imbens (2006) — Econometrica 74(1):235-267
# K-nearest-neighbor ATT estimate with regression-based bias correction.
# Bias correction removes the O(1/√n) bias from the matching step.

log.info("=== 8. NN Matching + Abadie-Imbens Bias Correction (K=%d) ===", MATCH_K)

def nn_match_att(Y, D, e, X_bc, K=3):
    """Nearest-neighbor ATT with Abadie-Imbens bias correction.
    Uses sklearn LR for bias-correction step to avoid add_constant issues."""
    from sklearn.linear_model import LinearRegression as _LR
    tr_idx = np.where(D==1)[0]
    ct_idx = np.where(D==0)[0]
    e_tr   = e[tr_idx]; e_ct = e[ct_idx]
    raw_list=[]; bc_list=[]
    for i, ti in enumerate(tr_idx):
        knn = ct_idx[np.argsort(np.abs(e_tr[i]-e_ct))[:K]]
        raw_list.append(Y[ti] - Y[knn].mean())
        if len(knn)>=2 and X_bc.shape[1]>0:
            try:
                reg    = _LR().fit(X_bc[knn], Y[knn])
                mu0_bc = reg.predict(X_bc[ti:ti+1])[0]
                bc_list.append(mu0_bc - Y[knn].mean())
            except Exception:
                bc_list.append(0.)
        else:
            bc_list.append(0.)
    tau_raw = np.mean(raw_list)
    tau_bc  = tau_raw - np.mean(bc_list)
    psi     = np.array(raw_list) - np.array(bc_list)
    se      = psi.std(ddof=1)/np.sqrt(len(psi))
    z       = tau_bc/se if se>0 else 0.
    return tau_raw, tau_bc, se, 2*(1-stats.norm.cdf(abs(z)))

X_bc = ADS_t[["line_red","line_orange","line_blue","log_dist"]].values
for out in outcomes:
    Y_t = ADS_t[out].values.astype(float)
    tau_r, tau_bc, se, p = nn_match_att(Y_t, D_t, e_t, X_bc, K=MATCH_K)
    ci_lo, ci_hi = tau_bc-1.96*se, tau_bc+1.96*se
    log.info("NN-Match [%s]: τ_raw=%.4f τ_BC=%.4f SE=%.4f p=%.4f CI=[%.4f,%.4f]",
             out,tau_r,tau_bc,se,p,ci_lo,ci_hi)
    results_store[f"nn_{out}"] = {"estimator":f"NN_K{MATCH_K}_AbadieBias",
        "outcome":out,"tau_raw":tau_r,"estimate":tau_bc,"se":se,"p_value":p,
        "ci_lo":ci_lo,"ci_hi":ci_hi,"n_treated":int(D_t.sum()),"K":MATCH_K,
        "ref":"Abadie_Imbens_2006_Econometrica_74_1"}

# ─── 9. GEOGRAPHIC RDD ───────────────────────────────────────────────────────
# Calonico, Cattaneo & Titiunik (2014) — Econometrica 82(6):2295-2326
# Local polynomial RD at the fill boundary (running var = signed distance).
# Bandwidth selected by LOO cross-validation minimizing MSE.
# Sign: running < 0 = inside fill (treated), running >= 0 = outside (control).

log.info("=== 9. Geographic RDD (CCT 2014) ===")

def tri_kernel(u, h):
    return np.maximum(0, 1 - np.abs(u/h))

def geo_rdd(Y, running, cutoff=0, h=None, p=1):
    abs_r = np.abs(running - cutoff)
    if h is None:
        h_grid = np.linspace(np.percentile(abs_r,10), np.percentile(abs_r,90), 15)
        cv = np.full(len(h_grid), np.inf)
        for j,hj in enumerate(h_grid):
            w = tri_kernel(running-cutoff, hj); mask=w>0
            if mask.sum()<6: continue
            loo=[]
            for idx in np.where(mask)[0]:
                tr=mask.copy(); tr[idx]=False; wt=w[tr]
                Xp=np.column_stack([(running[tr]-cutoff)**k for k in range(p+1)])
                try:
                    fit=sm.WLS(Y[tr],Xp,weights=wt).fit()
                    xi=np.array([(running[idx]-cutoff)**k for k in range(p+1)])
                    loo.append((Y[idx]-fit.predict(xi)[0])**2)
                except: pass
            cv[j]=np.mean(loo) if loo else np.inf
        h=h_grid[np.argmin(cv)]
        log.info("RDD CV-optimal bandwidth: %.1f m", h)
    kw=tri_kernel(running-cutoff, h)
    L=(running<cutoff)&(kw>0); R=(running>=cutoff)&(kw>0)
    if L.sum()<3 or R.sum()<3:
        log.warning("Insufficient RDD obs: n_left=%d n_right=%d", L.sum(), R.sum())
        return {"tau":np.nan,"se":np.nan,"p_value":np.nan,"h":h,"n_left":L.sum(),"n_right":R.sum()}
    def fit_s(mask):
        Xp=np.column_stack([(running[mask]-cutoff)**k for k in range(p+1)])
        return sm.WLS(Y[mask],Xp,weights=kw[mask]).fit()
    mL=fit_s(L); mR=fit_s(R)
    tau=mL.params[0]-mR.params[0]
    se=np.sqrt(mL.cov_params()[0,0]+mR.cov_params()[0,0])
    z=tau/se if se>0 else 0.
    return {"tau":tau,"se":se,"p_value":2*(1-stats.norm.cdf(abs(z))),"h":h,
            "n_left":int(L.sum()),"n_right":int(R.sum()),
            "mu_left":mL.params[0],"mu_right":mR.params[0]}

run = ADS["signed_dist_m"].values
for out in ["velocity_deficit_mph","track_restriction"]:
    Y_r = ADS[out].values.astype(float)
    r   = geo_rdd(Y_r, run)
    log.info("GeoRDD [%s]: τ=%.4f SE=%.4f p=%.4f h=%.0fm n_L=%d n_R=%d",
             out,r["tau"],r["se"],r["p_value"],r["h"],r["n_left"],r["n_right"])
    results_store[f"rdd_{out}"] = {"estimator":"GeoRDD_LocalPoly_CCTbw","outcome":out,
        **r,"n":int(len(ADS)),"ref":"Calonico_Cattaneo_Titiunik_2014_Econometrica_82_6"}

# RDD visualization
rdd_key = results_store["rdd_velocity_deficit_mph"]
fig, ax = plt.subplots(figsize=(10,5))
Y_r  = ADS["velocity_deficit_mph"].values.astype(float)
h_opt= rdd_key["h"]
ax.scatter(run, Y_r,
           c=["#e07b39" if x<0 else "#3a7abf" for x in run],
           alpha=0.6, s=40, zorder=3)
ax.axvline(0, color="black", lw=1.5, ls="--", label="Fill boundary (cutoff)")
ax.axvspan(-h_opt, h_opt, alpha=0.06, color="gray", label=f"Bandwidth ±{h_opt:.0f}m")
ax.set_xlabel("Signed Distance from Fill Boundary (m)\n(negative = inside fill)")
ax.set_ylabel("Velocity Deficit (mph)")
ax.set_title(
    f"Geographic RDD | Velocity Deficit\n"
    f"τ={rdd_key['tau']:.3f} mph  p={rdd_key['p_value']:.3f}  "
    f"n_left={rdd_key['n_left']}  n_right={rdd_key['n_right']}"
)
ax.legend(handles=[
    mpatches.Patch(color="#e07b39", label="Landfill (D=1)"),
    mpatches.Patch(color="#3a7abf", label="Non-Landfill (D=0)"),
    plt.Line2D([],[],color="black",ls="--",label="Fill boundary"),
    mpatches.Patch(color="gray",alpha=0.2,label=f"Bandwidth ±{h_opt:.0f}m"),
])
plt.tight_layout()
rdd_path = DERIVED_DIR / "causal_substrate_rdd_plot.png"
plt.savefig(rdd_path, dpi=150, bbox_inches="tight")
plt.close()
log.info("RDD plot: %s", rdd_path)

# ─── 10. ROSENBAUM SENSITIVITY BOUNDS ────────────────────────────────────────
# Rosenbaum (2002) — Observational Studies, Ch.4
# Gamma = how much hidden confounding would be needed to overturn inference.

log.info("=== 10. Rosenbaum Sensitivity Bounds ===")

def rosenbaum(Y, D, e, gamma_grid=None):
    if gamma_grid is None:
        gamma_grid = np.arange(1.0, 4.05, 0.1)
    tr  = np.where(D==1)[0]; ct = np.where(D==0)[0]
    e_t = e[tr]; e_c = e[ct]
    diffs=[]
    for i,ti in enumerate(tr):
        nn=ct[np.argmin(np.abs(e_t[i]-e_c))]
        diffs.append(Y[ti]-Y[nn])
    diffs=np.array(diffs)
    abs_d=np.abs(diffs); nz=abs_d>0
    d_nz=diffs[nz]; a_nz=abs_d[nz]
    ranks=stats.rankdata(a_nz)
    T_plus=np.sum(ranks[d_nz>0]); nn_z=len(d_nz)
    p_up=[]
    for g in gamma_grid:
        pb=g/(1+g)
        mu=pb*nn_z*(nn_z+1)/2
        va=pb*(1-pb)*nn_z*(nn_z+1)*(2*nn_z+1)/6
        z=(T_plus-mu)/np.sqrt(va) if va>0 else 0
        p_up.append(2*(1-stats.norm.cdf(abs(z))))
    p_up=np.array(p_up)
    ov=p_up>ALPHA
    g_star=gamma_grid[ov][0] if ov.any() else gamma_grid[-1]
    return {"gamma_grid":gamma_grid.tolist(),"p_upper":p_up.tolist(),
            "gamma_star":float(g_star),"T_plus":float(T_plus),"n_pairs":int(nn_z)}

for out in ["velocity_deficit_mph","Days_Active"]:
    Y_t = ADS_t[out].values.astype(float)
    s   = rosenbaum(Y_t, D_t, e_t)
    log.info("Rosenbaum [%s]: Γ*=%.2f  (confounder needs to inflate odds by ×%.1f to overturn)",
             out, s["gamma_star"], s["gamma_star"])
    results_store[f"rosenbaum_{out}"] = {"estimator":"Rosenbaum_Sensitivity",
        "outcome":out,"gamma_star":s["gamma_star"],"T_plus":s["T_plus"],
        "n_pairs":s["n_pairs"],"ref":"Rosenbaum_2002_ObservationalStudies_Ch4"}

# ─── 11. PLACEBO PERMUTATION TEST ────────────────────────────────────────────

log.info("=== 11. Placebo Permutation Test (N=%d) ===", N_PERM)

rng    = np.random.default_rng(seed=42)
X_ps2  = StandardScaler().fit_transform(ADS_t[X_cols].values)

def ipw_fast(Y, D, X_p):
    try:
        ps = LogisticRegression(max_iter=200,random_state=0).fit(X_p, D)
        e  = np.clip(ps.predict_proba(X_p)[:,1], 0.01, 0.99)
        w  = np.where(D==1, 1/e, 1/(1-e))
        return np.average(Y[D==1],weights=w[D==1]) - np.average(Y[D==0],weights=w[D==0])
    except: return 0.

for out in ["velocity_deficit_mph","track_restriction"]:
    Y_t   = ADS_t[out].values.astype(float)
    tau_obs = ipw_fast(Y_t, D_t, X_ps2)
    perms   = np.array([ipw_fast(Y_t, rng.permutation(D_t), X_ps2) for _ in range(N_PERM)])
    p_perm  = np.mean(np.abs(perms) >= abs(tau_obs))
    log.info("Permutation [%s]: τ_obs=%.4f  perm_p=%.4f  95th|perm|=%.4f",
             out, tau_obs, p_perm, np.percentile(np.abs(perms),95))
    results_store[f"perm_{out}"] = {"estimator":"PlaceboPermutation","outcome":out,
        "observed_tau":float(tau_obs),"perm_p":float(p_perm),"n_perm":N_PERM,
        "perm_95pct":float(np.percentile(np.abs(perms),95))}
    fig, ax = plt.subplots(figsize=(8,4))
    ax.hist(perms, bins=50, color="#3a7abf", alpha=0.7, label=f"Null (N={N_PERM})")
    ax.axvline(tau_obs, color="#e07b39", lw=2, label=f"Observed τ={tau_obs:.4f}")
    ax.axvline(-tau_obs, color="#e07b39", lw=2, ls="--", alpha=0.5)
    ax.set_xlabel(f"IPW ATE: {out}")
    ax.set_ylabel("Count")
    ax.set_title(f"Permutation Null | p={p_perm:.3f}")
    ax.legend()
    plt.tight_layout()
    pp = DERIVED_DIR / f"causal_substrate_placebo_{out}.png"
    plt.savefig(pp, dpi=150, bbox_inches="tight")
    plt.close()
    log.info("Permutation plot: %s", pp)

# ─── 12. POST-MATCHING BALANCE ───────────────────────────────────────────────

log.info("=== 12. Post-Matching Balance ===")

def matched_df_builder(df, D_col, ps_col, K):
    tr = df[df[D_col]==1]
    ct = df[df[D_col]==0]
    rows=[tr]
    for _,row in tr.iterrows():
        d=np.abs(ct[ps_col].values-row[ps_col])
        rows.append(ct.iloc[np.argsort(d)[:K]])
    return pd.concat(rows, ignore_index=True)

m_df      = matched_df_builder(ADS_t, "D", "ps", MATCH_K)
bal_pre   = pd.DataFrame([balance_row(c,ADS_t) for c in covariates]).assign(stage="pre")
bal_post  = pd.DataFrame([balance_row(c,m_df)  for c in covariates]).assign(stage="post")
bal_full  = pd.concat([bal_pre,bal_post], ignore_index=True)
log.info("\n%s", bal_full[["stage","variable","mean_fill","mean_nonfill","SMD","p_value"]].to_string(index=False))

bal_path = DERIVED_DIR / "causal_substrate_balance_table.csv"
bal_full.to_csv(bal_path, index=False)

post_smd  = bal_post["SMD"].dropna().abs()
frac_bal  = (post_smd<0.25).mean()
log.info("Post-match balance: %.0f%% covariates with SMD<0.25.", frac_bal*100)
if frac_bal < 0.75:
    log.warning("Poor post-match balance (<75%% covariates SMD<0.25). Interpret matching carefully.")

# ─── 13. SYNTHESIS ───────────────────────────────────────────────────────────

log.info("=== 13. Synthesis and Verdict ===")

primary = "velocity_deficit_mph"
est_set = {k:v for k,v in results_store.items()
           if primary in k and v.get("p_value") is not None
           and not np.isnan(v.get("p_value",np.nan))}

log.info("\n%s", "═"*70)
log.info("FINAL ESTIMATES — Effect of Artificial Fill on %s", primary)
log.info("%-32s %8s %8s %8s %20s", "Estimator","τ","SE","p-val","95% CI")
log.info("─"*70)
confirmed=0
for k,v in est_set.items():
    ci = f"[{v['ci_lo']:.4f}, {v['ci_hi']:.4f}]" if "ci_lo" in v else "     N/A"
    log.info("%-32s %8.4f %8.4f %8.4f %20s", k, v["estimate"],v["se"],v["p_value"],ci)
    if v["p_value"]<ALPHA and v["estimate"]>0:
        confirmed+=1

n_est=len(est_set)
log.info("─"*70)

if confirmed >= 2:
    verdict="SUPPORTED"
    msg=(f"Effect of Artificial Fill on {primary} SUPPORTED in {confirmed}/{n_est} "
         f"estimators (α={ALPHA}). The observed association is unlikely explained by "
         "measured confounders alone.")
elif confirmed==1:
    verdict="WEAK"
    msg=f"Only 1/{n_est} estimators significant. Evidence inconclusive — possibly underpowered."
else:
    verdict="NOT SUPPORTED"
    msg=f"0/{n_est} estimators significant. Null hypothesis cannot be rejected."

log.info("VERDICT: %s\n%s", verdict, msg)

# ─── 14. SAVE ────────────────────────────────────────────────────────────────

out_dict = {
    "verdict":verdict,"verdict_msg":msg,
    "n_obs":len(ADS),"n_trim":len(ADS_t),
    "trim_fraction":float(trim_fraction),
    "n_fill":n_fill,"n_nonfill":n_ctrl,
    "alpha":ALPHA,
    "estimators":results_store,
}
res_path = DERIVED_DIR / "causal_substrate_results.json"
with open(res_path,"w") as f:
    json.dump(out_dict, f, indent=2, default=str)
log.info("Results: %s", res_path)

prov = {
    "script":"08-causal-substrate-slowzones.py",
    "run_timestamp":pd.Timestamp.now().isoformat(),
    "sr_source":str(RAW_SR),
    "geology_source":str(SURFGEO_SHP),
    "fill_source":str(FILL_BOUNDARY),
    "n_sr_events":len(sr_events),
    "n_analytical":len(ADS),
    "geology_citation":CFG["geotechnical"]["geology_source_citation"],
}
prov_path = DERIVED_DIR / "provenance_causal_substrate.json"
with open(prov_path,"w") as f:
    json.dump(prov, f, indent=2)
log.info("Provenance: %s | Script 08 complete.", prov_path)
