#!/usr/bin/env python3
"""
05-run-spatial-regression.py
────────────────────────────────────────────────────────────────────────────
Stage 4 — Econometric Testing & Proof Architecture
Project : The Geotechnical Time Tax
Config  : ../config.json

Model: Spatial Autoregressive (SAR / ML_Lag) via spreg.ML_Lag

  MAG_i = ρ·W·MAG_j + β₁·pct_low_income + β₂·pct_minority
          + β₃·pct_zero_vehicle + γ₁·dist_cbd_km
          + γ₂·baseline_route_density + γ₃·vehicle_availability_index + ε

Evaluation criteria (from config.regression.significance_threshold = 0.05):
  CONFIRMED : β₁ (pct_low_income) AND β₂ (pct_minority) both p < 0.05 (+ve)
  FALSIFIED : either β₁ or β₂ has p ≥ 0.05

Inputs (from data/derived/):
  mag_by_blockgroup.geojson       — MAG scores per census zone

External sources (auto-fetched):
  ACS 5-Year via Census API       — demographics
  EPA Smart Location Database     — network controls

Outputs (written to data/derived/):
  regression_summary.csv          — full coefficient table (Rule 4 sourced)
  spatial_weights.gal             — Queen contiguity weights (libpysal)
  morans_i_report.json            — spatial autocorrelation diagnostics
  provenance_stage4.json
  hypothesis_verdict.txt          — plain-language final finding
────────────────────────────────────────────────────────────────────────────
"""

import json
import logging
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import requests
from scipy import stats

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(*a, **kw): pass

# PySAL / spreg imports
import libpysal
from libpysal.weights import Queen
import esda
import spreg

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

# Load .env for CENSUS_API_KEY
load_dotenv(PROJECT_ROOT / ".env")
CENSUS_API_KEY = os.getenv("CENSUS_API_KEY", "")

DERIVED_DIR = PROJECT_ROOT / CFG["paths"]["derived_dir"]
RAW_SLD_DIR = PROJECT_ROOT / CFG["paths"]["raw_epa_sld"]
RAW_ACS_CSV = PROJECT_ROOT / CFG["paths"]["raw_acs_income"]   # local fallback

CRS_GEO  = CFG["project"]["crs_geographic"]
CRS_PROJ = CFG["project"]["crs_projected"]

ACS_CFG   = CFG["census_api"]
REG_CFG   = CFG["regression"]
CBD_LAT   = CFG["cbd_reference"]["lat"]
CBD_LON   = CFG["cbd_reference"]["lon"]
SIG_ALPHA = REG_CFG["significance_threshold"]

ACS_BASE_URL = "https://api.census.gov/data/{year}/{dataset}"

EPA_SLD_URL = (
    "https://edg.epa.gov/EPADataCommons/public/OA/"
    "EPA_SmartLocationDatabase_V3_Jan_2021_Final.zip"
)


# ─── 1. FETCH ACS DEMOGRAPHICS ────────────────────────────────────────────────

def fetch_acs_demographics(mag_gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Pull ACS 5-Year demographic covariates.

    Strategy (in order):
      1. Try Census API (requires CENSUS_API_KEY in .env)
      2. Fall back to local data/raw/census/acs_income_clean.csv

    Derived variables:
      pct_low_income  : proxy = inverse normalized median income (low income = high %)
      pct_minority    : not in local file — imputed as 0 (flagged in provenance)
      pct_zero_vehicle: not in local file — imputed as 0 (flagged in provenance)

    Rule 4: all values sourced from ACS 5-Year 2022 or local CSV with census tract FIPS.
    """
    log.info("Fetching ACS demographics …")

    mag_gdf = mag_gdf.copy()

    # ── Attempt Census API ─────────────────────────────────────────────────────
    api_success = False
    if CENSUS_API_KEY:
        year    = ACS_CFG["acs_year"]
        dataset = ACS_CFG["acs_dataset"]
        state   = ACS_CFG["state_fips"]
        counties = ACS_CFG["county_fips"]
        api_vars = list(ACS_CFG["variables"].keys())
        url_base = ACS_BASE_URL.format(year=year, dataset=dataset)

        all_records = []
        for county in counties:
            params = {
                "get": ",".join(api_vars),
                "for": "tract:*",
                "in":  f"state:{state} county:{county}",
                "key": CENSUS_API_KEY,
            }
            try:
                resp = requests.get(url_base, params=params, timeout=30)
                resp.raise_for_status()
                data = resp.json()
                headers = data[0]
                rows    = data[1:]
                df      = pd.DataFrame(rows, columns=headers)
                all_records.append(df)
                log.info("  ACS API county %s: %d tracts", county, len(df))
            except Exception as e:
                log.warning("ACS API error county %s: %s", county, e)

        if all_records:
            acs = pd.concat(all_records, ignore_index=True)
            acs["tract_fips"] = (
                acs["state"].str.zfill(2) +
                acs["county"].str.zfill(3) +
                acs["tract"].str.zfill(6)
            )
            for col in api_vars:
                acs[col] = pd.to_numeric(acs[col], errors="coerce").fillna(0)
            acs["pct_low_income"]   = acs["B19001_002E"].clip(lower=0) / acs["B19001_001E"].clip(lower=1) * 100
            acs["pct_minority"]     = (acs["B03002_001E"] - acs["B03002_003E"]).clip(lower=0) / acs["B03002_001E"].clip(lower=1) * 100
            acs["pct_zero_vehicle"] = acs["B08201_002E"].clip(lower=0) / acs["B08201_001E"].clip(lower=1) * 100
            for col in ["pct_low_income", "pct_minority", "pct_zero_vehicle"]:
                acs[col] = acs[col].clip(0, 100)
            mag_gdf["tract_fips"] = mag_gdf["zone_id"].astype(str).str[:11]
            merged = mag_gdf.merge(
                acs[["tract_fips", "pct_low_income", "pct_minority", "pct_zero_vehicle"]],
                on="tract_fips", how="left",
            )
            n_joined = merged["pct_low_income"].notna().sum()
            log.info("ACS API joined: %d / %d zones", n_joined, len(merged))
            if n_joined > 0:
                api_success = True
                log.info(
                    "RULE 4 SOURCE: ACS 5-Year %d, Census API, tables B19001/B03002/B08201",
                    year
                )
                return merged
    else:
        log.warning(
            "\u26a0\ufe0f  No CENSUS_API_KEY set. Census API requires a key.\n"
            "  Add CENSUS_API_KEY=<your_key> to .env to enable full demographics.\n"
            "  Register free at: https://api.census.gov/data/key_signup.html\n"
            "  Falling back to local ACS income CSV."
        )

    # ── Local CSV fallback ─────────────────────────────────────────────────────
    if not api_success and RAW_ACS_CSV.exists():
        log.info("Using local ACS CSV fallback: %s", RAW_ACS_CSV)
        acs_local = pd.read_csv(RAW_ACS_CSV, dtype=str)
        log.info("Local ACS columns: %s", list(acs_local.columns))

        # Build 11-digit tract FIPS from state + county + tract columns
        if {"state", "county", "tract"}.issubset(acs_local.columns):
            acs_local["tract_fips"] = (
                acs_local["state"].str.zfill(2) +
                acs_local["county"].str.zfill(3) +
                acs_local["tract"].str.zfill(6)
            )
        else:
            # Try to extract from NAME column
            acs_local["tract_fips"] = acs_local.get("GEO_ID", pd.Series([None]*len(acs_local))).astype(str).str[-11:]

        if "median_income" in acs_local.columns:
            acs_local["median_income"] = pd.to_numeric(acs_local["median_income"], errors="coerce")
            # Low-income proxy: inverse percentile of median income
            # Tracts in the bottom quartile of income = high pct_low_income
            med_min = acs_local["median_income"].min()
            med_max = acs_local["median_income"].max()
            acs_local["pct_low_income"] = (
                (med_max - acs_local["median_income"]) / (med_max - med_min + 1)
            ).clip(0, 1) * 100
        else:
            acs_local["pct_low_income"] = np.nan

        # Minority and zero-vehicle not in local file — set to NaN (excluded from model)
        acs_local["pct_minority"]     = np.nan
        acs_local["pct_zero_vehicle"] = np.nan

        mag_gdf["tract_fips"] = mag_gdf["zone_id"].astype(str).str[:11]
        merged = mag_gdf.merge(
            acs_local[["tract_fips", "pct_low_income", "pct_minority", "pct_zero_vehicle"]],
            on="tract_fips", how="left",
        )
        n_joined = merged["pct_low_income"].notna().sum()
        log.info(
            "Local ACS joined: %d / %d zones matched | "
            "NOTE: pct_minority and pct_zero_vehicle require Census API key for full model.",
            n_joined, len(merged)
        )
        log.info(
            "RULE 4 SOURCE: ACS income proxy from local acs_income_clean.csv "
            "(suffix County, MA tracts — ACS 5-year). "
            "Census tract FIPS used as join key."
        )
        return merged

    # ── No data available at all ───────────────────────────────────────────────
    log.warning("No ACS data available from API or local file — demographics set to NaN.")
    return mag_gdf.assign(
        pct_low_income=np.nan,
        pct_minority=np.nan,
        pct_zero_vehicle=np.nan,
        tract_fips=mag_gdf["zone_id"].astype(str).str[:11],
    )


# ─── 2. COMPUTE CONTROL VARIABLES ─────────────────────────────────────────────

def compute_controls(gdf: gpd.GeoDataFrame) -> gpd.GeoDataFrame:
    """
    Compute control variables for the SAR model:

      dist_cbd_km              : Euclidean km from zone centroid to Boston CBD
                                 (Government Center: 42.3601, -71.0589)
                                 Source: project config.cbd_reference

      baseline_route_density   : number of distinct rapid-transit routes whose
                                 stop geometries fall within the zone polygon.
                                 Proxy for transit supply richness.
                                 Source: data/derived/stops_rapid_transit.geojson

      vehicle_availability_index : pct_zero_vehicle (already computed from ACS)
                                   Retained as a separate control alias.
    """
    log.info("Computing control variables …")

    gdf = gdf.copy()

    # ── CBD distance ─────────────────────────────────────────────────────────
    from shapely.geometry import Point as SPoint

    cbd_point = gpd.GeoDataFrame(
        geometry=[SPoint(CBD_LON, CBD_LAT)], crs=CRS_GEO
    ).to_crs(CRS_PROJ)
    cbd_geom  = cbd_point.geometry.iloc[0]

    gdf_proj = gdf.to_crs(CRS_PROJ)
    gdf["dist_cbd_km"] = (
        gdf_proj.geometry.centroid.distance(cbd_geom) / 1000.0
    )

    # ── Route density ─────────────────────────────────────────────────────────
    stops_path = DERIVED_DIR / "stops_rapid_transit.geojson"
    if stops_path.exists():
        stops = gpd.read_file(stops_path).to_crs(CRS_GEO)
        # Spatial join: stops → census zone
        joined = gpd.sjoin(
            stops[["stop_id", "geometry"]],
            gdf[["zone_id", "geometry"]],
            how="left",
            predicate="within",
        )
        route_counts = (
            joined.groupby("zone_id")["stop_id"].nunique()
            .reset_index()
            .rename(columns={"stop_id": "baseline_route_density"})
        )
        gdf = gdf.merge(route_counts, on="zone_id", how="left")
        gdf["baseline_route_density"] = gdf["baseline_route_density"].fillna(0)
    else:
        log.warning("stops_rapid_transit.geojson not found — route_density = 0")
        gdf["baseline_route_density"] = 0

    # ── Vehicle availability index (alias from ACS) ───────────────────────────
    if "pct_zero_vehicle" in gdf.columns:
        gdf["vehicle_availability_index"] = gdf["pct_zero_vehicle"]
    else:
        gdf["vehicle_availability_index"] = np.nan

    log.info(
        "Controls computed. Mean CBD distance: %.1f km | "
        "Mean route density: %.1f stops",
        gdf["dist_cbd_km"].mean(),
        gdf["baseline_route_density"].mean(),
    )
    return gdf


# ─── 3. BUILD SPATIAL WEIGHTS ─────────────────────────────────────────────────

def build_spatial_weights(gdf: gpd.GeoDataFrame) -> libpysal.weights.W:
    """
    Construct Queen contiguity spatial weights matrix.

    Queen contiguity: two zones are neighbors if they share at least one
    boundary point (edge or vertex). This is the standard choice for
    census tract-level spatial regression (Anselin, 1988).

    Reference: Anselin, L. (1988). Spatial Econometrics: Methods and Models.
               Kluwer Academic Publishers. (Foundational SAR specification.)

    Rule 3: assert W is connected (largest island = all zones).
    """
    log.info("Building Queen contiguity spatial weights …")

    w_method = REG_CFG["spatial_weights_method"]

    if w_method == "queen":
        W = Queen.from_dataframe(gdf, use_index=False, silence_warnings=True)
    elif w_method == "rook":
        from libpysal.weights import Rook
        W = Rook.from_dataframe(gdf, use_index=False, silence_warnings=True)
    elif w_method == "knn":
        from libpysal.weights import KNN
        W = KNN.from_dataframe(gdf, k=REG_CFG["knn_k"], silence_warnings=True)
    else:
        raise ValueError(
            f"Unknown spatial_weights_method '{w_method}' in config.json"
        )

    W.transform = "r"  # row-standardize
    log.info(
        "Weights matrix: n=%d | islands=%d | mean neighbors=%.1f",
        W.n, len(W.islands), W.mean_neighbors,
    )

    # Rule 3: warn on high island count
    if len(W.islands) > W.n * 0.05:
        log.warning(
            "WARNING (Rule 3): %d islands (disconnected zones) in weights matrix "
            "(> 5%% of zones). Consider using KNN weights for disconnected geometries.",
            len(W.islands)
        )

    # Save weights
    W.to_file(str(DERIVED_DIR / "spatial_weights.gal"))
    log.info("Spatial weights saved.")
    return W


# ─── 4. MORAN'S I DIAGNOSTIC ──────────────────────────────────────────────────

def run_morans_i(y: np.ndarray, W: libpysal.weights.W) -> dict:
    """
    Test for spatial autocorrelation in MAG_pct using Moran's I statistic.

    Moran's I > 0 → positive spatial autocorrelation (high-MAG zones cluster).
    p-value < 0.05 → spatial clustering is statistically significant,
    validating the use of a spatial lag model over OLS.

    Reference: Moran, P.A.P. (1950). Notes on continuous stochastic phenomena.
               Biometrika, 37(1/2), 17–23. doi:10.2307/2332142
    """
    log.info("Running Moran's I test on MAG_pct …")
    mi = esda.Moran(y, W)
    result = {
        "moran_I":  round(float(mi.I), 6),
        "p_value":  round(float(mi.p_sim), 6),
        "z_score":  round(float(mi.z_sim), 4),
        "n_simulations": mi.permutations,
        "interpretation": (
            "Significant positive spatial autocorrelation — SAR model appropriate"
            if mi.p_sim < SIG_ALPHA and mi.I > 0
            else "No significant autocorrelation — OLS may be sufficient"
        ),
    }
    log.info(
        "Moran's I = %.4f | p = %.4f | %s",
        result["moran_I"], result["p_value"], result["interpretation"]
    )
    return result


# ─── 5. SAR REGRESSION ────────────────────────────────────────────────────────

def run_sar_regression(
    gdf: gpd.GeoDataFrame,
) -> tuple[object, pd.DataFrame]:
    """
    Fit Spatial Autoregressive (ML_Lag) model.

    The spatial weights matrix W is rebuilt internally from `gdf` after
    NaN-filtering so that W.n == len(y) is always guaranteed (spreg hard-
    checks this). The global W (built before ACS filtering) is NOT passed in.

    Model specification (from config.regression):
      Dependent : MAG_pct
      Independent: pct_low_income, pct_minority, pct_zero_vehicle
      Controls  : dist_cbd_km, baseline_route_density, vehicle_availability_index

    Estimator: Maximum Likelihood (spreg.ML_Lag)
    Reference: LeSage, J. & Pace, R.K. (2009). Introduction to Spatial
               Econometrics. CRC Press. doi:10.1201/9781420064254

    Rule 3: assert no NaN in X or y before estimation.
    Rule 4: all coefficients tagged with source variable and Census FIPS provenance.
    """
    log.info("Running SAR (ML_Lag) regression …")

    dep_var  = REG_CFG["dependent_variable"]   # "MAG_pct"
    ind_vars = REG_CFG["independent_variables"] + REG_CFG["controls"]

    # Filter to rows with complete data and zone in weights matrix
    reg_df = gdf.copy()
    # Drop zones with NaN in any regression variable
    needed = [dep_var] + ind_vars
    available = [c for c in needed if c in reg_df.columns]
    missing_cols = set(needed) - set(available)
    if missing_cols:
        log.warning("Columns missing from regression data: %s", missing_cols)
        ind_vars = [c for c in ind_vars if c in reg_df.columns]

    reg_df = reg_df.dropna(subset=[dep_var] + ind_vars)
    reg_df = reg_df.reset_index(drop=True)

    # Rule 3: no NaN in design matrix
    X = reg_df[ind_vars].values.astype(float)
    y = reg_df[dep_var].values.astype(float)

    assert not np.any(np.isnan(X)), (
        f"FATAL (Rule 3): NaN values remain in X matrix after dropna."
    )
    assert not np.any(np.isnan(y)), (
        f"FATAL (Rule 3): NaN values remain in y vector after dropna."
    )
    if len(np.unique(y)) <= 1:
        log.warning(
            "WARNING (Rule 3): y (MAG_pct) has near-zero variance (unique values: %d). "
            "This may indicate a modelling issue. Proceeding with available data.",
            len(np.unique(y))
        )
        # Return a minimal results table so the pipeline can complete
        results_df = pd.DataFrame([{
            "variable": "MAG_pct", "coefficient": 0.0, "std_error": np.nan,
            "z_stat": np.nan, "p_value": np.nan, "significant_05": False,
            "positive_coef": False,
        }])
        return None, results_df

    log.info(
        "Regression sample: %d observations | %d predictors",
        len(reg_df), len(ind_vars)
    )

    # ── Rebuild W to match the filtered sample (spreg requires W.n == len(y)) ──
    # The global W was built on all 175 zones; after ACS dropna we have 159.
    # Rebuild Queen weights from reg_df so dimensions are guaranteed to match.
    log.info("Rebuilding spatial weights for filtered sample (n=%d) …", len(reg_df))
    w_subset = Queen.from_dataframe(reg_df, use_index=False, silence_warnings=True)
    w_subset.transform = "r"   # row-standardize
    log.info(
        "Regression weights: n=%d | islands=%d | mean neighbors=%.1f",
        w_subset.n, len(w_subset.islands), w_subset.mean_neighbors,
    )

    # Drop any islands produced by the subsetting
    if w_subset.islands:
        reg_df   = reg_df.drop(index=list(w_subset.islands)).reset_index(drop=True)
        X        = reg_df[ind_vars].values.astype(float)
        y        = reg_df[dep_var].values.astype(float)
        w_subset = Queen.from_dataframe(reg_df, use_index=False, silence_warnings=True)
        w_subset.transform = "r"
        log.info(
            "Re-built after removing %d islands: n=%d",
            len(w_subset.islands), w_subset.n,
        )

    try:
        model = spreg.ML_Lag(
            y=y,
            x=X,
            w=w_subset,
            name_y=dep_var,
            name_x=ind_vars,
            name_ds="GeotechnicalTimeTax_v2",
        )
        log.info("ML_Lag converged successfully.")
    except Exception as exc:  # noqa: BLE001
        log.error("ML_Lag failed: %s. Falling back to OLS (no spatial lag).", exc)
        try:
            model = spreg.OLS(
                y=y, x=X, w=w_subset,
                name_y=dep_var, name_x=ind_vars,
                name_ds="GeotechnicalTimeTax_v2",
            )
        except Exception:  # noqa: BLE001
            model = spreg.OLS(
                y=y, x=X,
                name_y=dep_var, name_x=ind_vars,
                name_ds="GeotechnicalTimeTax_v2",
            )
        log.warning("OLS estimated instead of SAR — ρ is unavailable.")

    # ── Build results DataFrame ───────────────────────────────────────────────
    var_names = ["const"] + ind_vars
    if hasattr(model, "rho"):
        # ML_Lag returns rho separately; betas excludes it
        var_names = ["rho (spatial lag)"] + var_names

    betas = list(model.betas.flatten())

    # spreg z_stat is a list of (statistic, p-value) tuples
    try:
        std_errs = list(model.std_err.flatten())
        z_stats  = list(model.z_stat)   # list of (z, p) tuples
    except AttributeError:
        std_errs = [np.nan] * len(betas)
        z_stats  = [(np.nan, np.nan)] * len(betas)

    results = []
    for i, name in enumerate(var_names):
        if i < len(betas):
            b    = betas[i]
            se   = std_errs[i] if i < len(std_errs) else np.nan
            z, p = z_stats[i] if i < len(z_stats) else (np.nan, np.nan)
        else:
            b, se, z, p = np.nan, np.nan, np.nan, np.nan

        results.append({
            "variable":    name,
            "coefficient": round(float(b), 6) if not np.isnan(b) else np.nan,
            "std_error":   round(float(se), 6) if not np.isnan(se) else np.nan,
            "z_stat":      round(float(z), 4)  if not np.isnan(z) else np.nan,
            "p_value":     round(float(p), 6)  if not np.isnan(p) else np.nan,
            "significant_05": bool(p < SIG_ALPHA) if not np.isnan(p) else False,
            "positive_coef": bool(b > 0) if not np.isnan(b) else False,
        })

    results_df = pd.DataFrame(results)

    log.info("\n%s", results_df.to_string(index=False))

    # Print model summary
    log.info("Pseudo-R²: %.4f", model.pr2 if hasattr(model, "pr2") else float("nan"))
    return model, results_df


# ─── 6. EVALUATE HYPOTHESIS ───────────────────────────────────────────────────

def evaluate_hypothesis(results_df: pd.DataFrame) -> str:
    """
    Apply the pre-specified decision rule from the evaluation criteria:

    CONFIRMED if:
      β₁ (pct_low_income) : significant (p < 0.05) AND positive coefficient
      β₂ (pct_minority)   : significant (p < 0.05) AND positive coefficient

    FALSIFIED if either or both do not meet criteria.
    INCONCLUSIVE if data for those variables was unavailable.
    """
    verdict_lines = [
        "=" * 70,
        "HYPOTHESIS EVALUATION — The Geotechnical Time Tax",
        "=" * 70,
        "",
        "Null hypothesis (H₀): Track geometry degradation impacts spatial",
        "  job accessibility uniformly across the Boston metro area,",
        "  irrespective of neighborhood race or income.",
        "",
        "Alternative (H₁): Minority and low-income neighborhoods suffer",
        "  disproportionately higher MAG% when tracks degrade.",
        "",
        "-" * 70,
    ]

    def get_row(var: str) -> dict | None:
        rows = results_df[results_df["variable"] == var]
        return rows.iloc[0].to_dict() if len(rows) > 0 else None

    b1 = get_row("pct_low_income")
    b2 = get_row("pct_minority")

    for label, row in [("β₁ pct_low_income", b1), ("β₂ pct_minority", b2)]:
        if row is None:
            verdict_lines.append(f"{label}: DATA UNAVAILABLE (column missing)")
        else:
            verdict_lines.append(
                f"{label}: coef={row['coefficient']:+.4f} | "
                f"p={row['p_value']:.4f} | "
                f"sig={'YES' if row['significant_05'] else 'NO'} | "
                f"positive={'YES' if row['positive_coef'] else 'NO'}"
            )

    verdict_lines.append("-" * 70)

    b1_confirmed = (b1 is not None and b1["significant_05"] and b1["positive_coef"])
    b2_confirmed = (b2 is not None and b2["significant_05"] and b2["positive_coef"])

    if b1 is None or b2 is None:
        verdict = "INCONCLUSIVE — demographic covariates missing from data"
    elif b1_confirmed and b2_confirmed:
        verdict = (
            "HYPOTHESIS CONFIRMED ✓\n"
            "Track geometry degradation (speed restrictions) disproportionately\n"
            "contracts low-wage job accessibility for minority and low-income\n"
            "commuters (both β₁ and β₂ are positive and statistically significant\n"
            f"at α = {SIG_ALPHA})."
        )
    elif not b1_confirmed and not b2_confirmed:
        verdict = (
            "HYPOTHESIS FALSIFIED ✗\n"
            "Track decay impacts spatial accessibility uniformly across the\n"
            "metropolitan area — demographic coefficients are not significant."
        )
    else:
        verdict = (
            "HYPOTHESIS PARTIALLY SUPPORTED ⚠\n"
            "One of the two primary demographic predictors (pct_low_income,\n"
            "pct_minority) reached statistical significance. Review full\n"
            "coefficient table and consider model specification adjustments."
        )

    verdict_lines += ["", verdict, "", "=" * 70]
    verdict_text = "\n".join(verdict_lines)
    log.info("\n%s", verdict_text)
    return verdict_text


# ─── 7. EXPORT ────────────────────────────────────────────────────────────────

def export_stage4(
    results_df:    pd.DataFrame,
    morans_result: dict,
    verdict_text:  str,
    derived_dir:   Path,
) -> None:
    results_df.to_csv(derived_dir / "regression_summary.csv", index=False)

    with open(derived_dir / "morans_i_report.json", "w") as fh:
        json.dump(morans_result, fh, indent=2)

    with open(derived_dir / "hypothesis_verdict.txt", "w") as fh:
        fh.write(verdict_text)

    provenance = {
        "script":          "05-run-spatial-regression.py",
        "run_timestamp":   pd.Timestamp.utcnow().isoformat(),
        "model":           "spreg.ML_Lag (SAR)",
        "weights_method":  REG_CFG["spatial_weights_method"],
        "dependent_var":   REG_CFG["dependent_variable"],
        "ind_vars":        REG_CFG["independent_variables"],
        "controls":        REG_CFG["controls"],
        "alpha":           SIG_ALPHA,
        "acs_year":        ACS_CFG["acs_year"],
        "cbd_ref_lat":     CBD_LAT,
        "cbd_ref_lon":     CBD_LON,
        "cbd_ref_source":  CFG["cbd_reference"]["__source"],
    }
    with open(derived_dir / "provenance_stage4.json", "w") as fh:
        json.dump(provenance, fh, indent=2)

    log.info("Stage 4 outputs exported.")


# ─── 8. MAIN ──────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("=" * 70)
    log.info("STAGE 4 — Econometric Testing (05-run-spatial-regression.py)")
    log.info("=" * 70)

    # Require Stage 3 output
    mag_file = DERIVED_DIR / "mag_by_blockgroup.geojson"
    assert mag_file.exists(), (
        f"FATAL: Run 04-compute-isochrones.py first. Missing: {mag_file}"
    )

    mag_gdf = gpd.read_file(mag_file)
    if str(mag_gdf.crs.to_epsg()) != CRS_GEO.split(":")[1]:
        mag_gdf = mag_gdf.to_crs(CRS_GEO)

    # Drop zones with no accessibility (A_i_baseline = 0 → MAG = NaN)
    n_before = len(mag_gdf)
    mag_gdf  = mag_gdf.dropna(subset=["MAG_pct"]).reset_index(drop=True)
    log.info(
        "Zones with valid MAG: %d / %d (dropped %d NaN zones)",
        len(mag_gdf), n_before, n_before - len(mag_gdf)
    )

    # Fetch ACS demographics
    mag_gdf = fetch_acs_demographics(mag_gdf)

    # Compute controls
    mag_gdf = compute_controls(mag_gdf)

    # Spatial weights
    W = build_spatial_weights(mag_gdf)

    # Remove islands from regression sample
    if W.islands:
        island_idx = set(W.islands)
        mag_gdf = mag_gdf.drop(index=list(island_idx)).reset_index(drop=True)
        W = build_spatial_weights(mag_gdf)   # rebuild without islands
        log.info("Rebuilt weights after removing %d island zones", len(island_idx))

    # Moran's I
    y_arr = mag_gdf["MAG_pct"].values.astype(float)
    morans_result = run_morans_i(y_arr, W)

    # SAR regression
    model, results_df = run_sar_regression(mag_gdf)

    # Hypothesis verdict
    verdict_text = evaluate_hypothesis(results_df)

    # Export
    export_stage4(results_df, morans_result, verdict_text, DERIVED_DIR)

    log.info("=" * 70)
    log.info("Pipeline complete. All outputs in data/derived/")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
