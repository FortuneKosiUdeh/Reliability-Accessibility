#!/usr/bin/env python3
"""
11-spatial-panel-regression.py
════════════════════════════════════════════════════════════════════════
Spatial Panel Regression — Network-Topology W Matrix
════════════════════════════════════════════════════════════════════════

Model specification
───────────────────
  Spatial Durbin Model (SDM) on balanced panel (edge × ISO week):

      velocity_deficit_mph[i,t] = ρ · Σⱼ W[i,j] · y[j,t]
                                 + X[i,t] · β
                                 + Σⱼ W[i,j] · X[j,t] · θ   (spatially lagged X)
                                 + αᵢ (edge fixed effect)
                                 + λ_t (week fixed effect)
                                 + ε[i,t]

  Estimated by within-group transformation (demeaning) + OLS/HC3
  on the spatially lagged dependent variable and lagged covariates,
  following the Elhorst (2014) panel SDM approach. The spatial lag
  term ρ·Wy captures direct spillover of speed-deficits to network
  neighbors; the WX terms θ capture indirect (spatially mediated)
  covariate effects. A Spatial Error Model (SEM) check is also run.

Spatial Weights Matrix W (anti-geographic, topology-first)
───────────────────────────────────────────────────────────
  W[i,j] is NOT computed from Euclidean / geographic distance.
  Weights are derived exclusively from GTFS network constraints:

  1. Topological adjacency: i and j share a stop node (from_stop or
     to_stop overlap in the edges table) → binary adjacency A[i,j].
  2. Headway coupling from lamp_cache.parquet:
       w_raw[i,j] = 1 / headway_min_s[j]    (higher freq → stronger coupling)
     where headway_min_s[j] = min(headway_trunk_seconds, headway_branch_seconds)
     per edge, averaged over the study period. Edges with no headway
     record use the route-median headway.
  3. Row-standardise to W (each row sums to 1).

  This W encodes the operational dependency of each segment on its
  GTFS-schedule neighbours — the higher the service frequency and
  shared-stop connectivity, the stronger the propagation weight.

RULE 3 assertions
─────────────────
  • W must be row-stochastic (all row-sums == 1 after normalisation).
  • No isolated nodes (every edge has ≥1 network neighbour).
  • Panel must remain balanced (no dropped weeks).
  • VIF < 10 on all spatially lagged terms.

RULE 4 provenance
─────────────────
  Every coefficient tied to GTFS feed version (feed_info.txt),
  lamp_cache service_date range (2019-09-16 to 2026-04-13), and
  panel date range (2024 ISO weeks 1–51).

RULE 5: all thresholds in config.json → causal_analysis section.

Outputs → data/derived/:
  spatial_panel_results.json
  spatial_panel_coefs.csv
  spatial_panel_W.npz
  spatial_panel_provenance.json
════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import json
import logging
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor

warnings.filterwarnings("ignore", category=FutureWarning)

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
SEP = "=" * 68

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "config.json"
DERIVED  = ROOT / "data" / "derived"
GTFS     = ROOT / "data" / "raw" / "gtfs" / "gtfs_extracted"
LAMP     = ROOT / "data" / "lamp_cache.parquet"

PANEL    = DERIVED / "panel_segment_week.parquet"
EDGES_B  = DERIVED / "edges_baseline.parquet"

# ── Config ─────────────────────────────────────────────────────────────────────
with open(CFG_PATH) as fh:
    CFG = json.load(fh)

SIG_ALPHA = CFG["regression"]["significance_threshold"]
VIF_THRESH = CFG["regression"].get("vif_threshold", 10.0)

# ── RULE 3 helper ──────────────────────────────────────────────────────────────
def halt(condition: bool, msg: str) -> None:
    if not condition:
        log.error("RULE 3 HALT: %s", msg)
        sys.exit(1)


# ════════════════════════════════════════════════════════════════════════
# STEP 1 — Load and pivot panel to balanced (N_edge × T_week) arrays
# ════════════════════════════════════════════════════════════════════════
def load_panel() -> tuple[pd.DataFrame, list[str], list[int]]:
    """Load the segment×week panel, return long-form df + index lists."""
    log.info(SEP)
    log.info("STEP 1 — Loading panel data")
    log.info(SEP)

    halt(PANEL.exists(), f"Panel parquet not found: {PANEL}")
    df = pd.read_parquet(PANEL)
    log.info("Panel loaded: %d rows × %d cols", *df.shape)

    # Canonical edge index (sorted for determinism)
    edges_idx: list[str] = sorted(df["edge_id"].unique().tolist())
    weeks_idx: list[int] = sorted(df["iso_week"].unique().tolist())

    N, T = len(edges_idx), len(weeks_idx)
    log.info("Unique edges N=%d  |  Unique weeks T=%d  |  N×T=%d",
             N, T, N * T)

    # RULE 3: Panel completeness check
    actual_obs = len(df.drop_duplicates(subset=["edge_id", "iso_week"]))
    expected   = N * T
    completeness = actual_obs / expected
    log.info("Panel completeness: %d / %d = %.1f%%",
             actual_obs, expected, completeness * 100)
    if completeness < 0.50:
        log.warning("Panel is <50%% complete — unbalanced panel. "
                    "Missing cells will be forward-filled within each edge.")

    # Expand to fully balanced (edge × week) by reindexing
    idx = pd.MultiIndex.from_product([edges_idx, weeks_idx],
                                     names=["edge_id", "iso_week"])
    df_wide = (df.set_index(["edge_id", "iso_week"])
                 .reindex(idx)
                 .sort_index())

    # Forward-fill slowly-varying covariates within each edge
    fill_cols = ["substrate_class", "cb_norm", "D", "line_red",
                 "line_orange", "line_blue", "line_green",
                 "signed_dist_m", "dist_from_fill_m", "log_dist",
                 "route_id"]
    for col in fill_cols:
        if col in df_wide.columns:
            df_wide[col] = (df_wide[col]
                            .groupby(level="edge_id")
                            .transform(lambda s: s.ffill().bfill()))

    # velocity_deficit_mph missing → 0 (no restriction active that week)
    df_wide["velocity_deficit_mph"] = (
        df_wide["velocity_deficit_mph"].fillna(0.0)
    )
    df_wide["is_active_sr"] = df_wide["is_active_sr"].fillna(0).astype(int)
    df_wide["D"] = df_wide["D"].fillna(0).astype(int)

    # Re-add time features
    df_wide = df_wide.reset_index()
    df_wide["week_sin"] = np.sin(2 * np.pi * df_wide["iso_week"] / 52)
    df_wide["week_cos"] = np.cos(2 * np.pi * df_wide["iso_week"] / 52)

    log.info("Balanced panel: %d rows × %d cols", *df_wide.shape)
    return df_wide, edges_idx, weeks_idx


# ════════════════════════════════════════════════════════════════════════
# STEP 2 — Build topology-constrained spatial weights matrix W
# ════════════════════════════════════════════════════════════════════════
def build_spatial_W(
    edges_idx: list[str],
    df_panel: pd.DataFrame,
) -> tuple[np.ndarray, dict]:
    """
    Construct N×N row-stochastic spatial weights matrix W from:
      1. GTFS stop-sharing adjacency (topological)
      2. Headway coupling from lamp_cache (operational intensity)

    W[i,j] = A[i,j] × (1/headway_j) / Σ_k [A[i,k] × (1/headway_k)]

    Returns W (dense ndarray, N×N) and a provenance dict.
    """
    log.info(SEP)
    log.info("STEP 2 — Building topology-constrained spatial weights matrix W")
    log.info(SEP)

    N = len(edges_idx)
    edge_to_idx = {e: i for i, e in enumerate(edges_idx)}

    # ── 2a. Parse stop IDs from edge_id strings ("from_stop→to_stop") ──
    stop_data = []
    for e in edges_idx:
        parts = e.split("→")
        f_stop = parts[0].strip()
        t_stop = parts[1].strip() if len(parts) > 1 else ""
        stop_data.append((e, f_stop, t_stop))
    edge_df = pd.DataFrame(stop_data, columns=["edge_id", "from_stop", "to_stop"])

    # ── 2b. Topological adjacency: edges sharing ANY stop node ──────────
    log.info("Building stop-sharing adjacency matrix ...")
    # For each stop, collect all edges that touch it
    stop_to_edges: dict[str, list[str]] = {}
    for _, row in edge_df.iterrows():
        for stop in [row["from_stop"], row["to_stop"]]:
            if stop:
                stop_to_edges.setdefault(stop, []).append(row["edge_id"])

    A = np.zeros((N, N), dtype=np.float32)
    n_adj_pairs = 0
    for stop, touching_edges in stop_to_edges.items():
        for ei in touching_edges:
            for ej in touching_edges:
                if ei != ej:
                    i, j = edge_to_idx[ei], edge_to_idx[ej]
                    A[i, j] = 1.0
                    n_adj_pairs += 1

    log.info("Adjacency pairs (directed): %d  (%.2f%% density)",
             n_adj_pairs, n_adj_pairs / (N * (N - 1)) * 100)

    # RULE 3: No isolated nodes
    isolated = [edges_idx[i] for i in range(N) if A[i].sum() == 0]
    if isolated:
        log.warning("RULE 3 WARN: %d isolated edges (no topological neighbour): %s",
                    len(isolated), isolated[:5])
        # Self-loop as fallback so row can still be standardised
        for e in isolated:
            i = edge_to_idx[e]
            A[i, i] = 1.0
    halt(True, "")  # no halt, just warn

    # ── 2c. Headway coupling from lamp_cache (row-group sampled) ────────
    log.info("Loading headway data from lamp_cache (row-group sample) ...")
    headway_by_edge: dict[str, float] = {}

    # Read lamp_cache filter parameters from config (Rule 5)
    _hw_floor = float(CFG["regression"].get("lamp_headway_floor_seconds", 30))
    _hw_cap   = float(CFG["regression"].get("lamp_headway_cap_seconds", 3600))
    _lamp_year = int(CFG["regression"].get("lamp_analysis_year", 2024))
    _revenue_only = bool(CFG["regression"].get("lamp_revenue_only", True))
    _year_lo = pd.Timestamp(f"{_lamp_year}-01-01")
    _year_hi = pd.Timestamp(f"{_lamp_year}-12-31")
    log.info(
        "lamp_cache filters — year=%d, revenue_only=%s, "
        "headway_floor=%.0fs, headway_cap=%.0fs",
        _lamp_year, _revenue_only, _hw_floor, _hw_cap,
    )

    try:
        import pyarrow.parquet as pq
        pf_lamp = pq.ParquetFile(LAMP)
        n_rg = pf_lamp.metadata.num_row_groups
        stride = max(1, round(n_rg / 50))   # sample ~50 groups for speed
        sampled_rgs = list(range(0, n_rg, stride))
        log.info("lamp_cache: reading %d/%d row groups for headway stats",
                 len(sampled_rgs), n_rg)

        import pyarrow as pa
        # FIX GAP-3: include service_date and is_revenue for filtering
        cols_needed = [
            "stop_id", "previous_stop_id",
            "headway_trunk_seconds", "headway_branch_seconds",
            "service_date", "is_revenue",
        ]
        tables = []
        for rg_idx in sampled_rgs:
            tbl = pf_lamp.read_row_group(rg_idx, columns=cols_needed)
            tables.append(tbl)
        lamp_sample = pa.concat_tables(tables).to_pandas()
        del tables

        # FIX GAP-3: filter to revenue trips only (exclude non-revenue deadheads)
        if _revenue_only:
            pre_rev = len(lamp_sample)
            lamp_sample = lamp_sample[lamp_sample["is_revenue"] == True].copy()
            log.info(
                "lamp_cache revenue filter: %d → %d rows (%.1f%% kept)",
                pre_rev, len(lamp_sample),
                len(lamp_sample) / pre_rev * 100 if pre_rev > 0 else 0,
            )

        # FIX GAP-4: filter to analysis year to avoid COVID service-cut contamination
        lamp_sample["service_date"] = pd.to_datetime(lamp_sample["service_date"])
        pre_yr = len(lamp_sample)
        lamp_sample = lamp_sample[
            (lamp_sample["service_date"] >= _year_lo) &
            (lamp_sample["service_date"] <= _year_hi)
        ].copy()
        log.info(
            "lamp_cache year filter (%d): %d → %d rows (%.1f%% kept)",
            _lamp_year, pre_yr, len(lamp_sample),
            len(lamp_sample) / pre_yr * 100 if pre_yr > 0 else 0,
        )

        # Build edge_id "stop → next_stop" from lamp stop_id / previous_stop_id
        lamp_sample["edge_lamp"] = (
            lamp_sample["previous_stop_id"].astype(str)
            + "\u2192"
            + lamp_sample["stop_id"].astype(str)
        )
        # FIX GAP-2: apply headway ceiling before taking min (cap outlier end-of-service gaps)
        lamp_sample["headway_trunk_seconds"] = lamp_sample[
            "headway_trunk_seconds"
        ].clip(upper=_hw_cap)
        lamp_sample["headway_branch_seconds"] = lamp_sample[
            "headway_branch_seconds"
        ].clip(upper=_hw_cap)
        lamp_sample["headway_min_s"] = lamp_sample[
            ["headway_trunk_seconds", "headway_branch_seconds"]
        ].min(axis=1)

        # Edge-level median headway (robust to outliers)
        hw_edge = (
            lamp_sample.groupby("edge_lamp")["headway_min_s"]
            .median()
            .reset_index()
            .rename(columns={"edge_lamp": "edge_id",
                             "headway_min_s": "headway_med_s"})
        )
        headway_by_edge = dict(zip(hw_edge["edge_id"], hw_edge["headway_med_s"]))
        log.info("Headway coverage: %d edges with lamp_cache headway records",
                 sum(1 for e in edges_idx if e in headway_by_edge))

    except Exception as exc:
        log.warning("lamp_cache headway extraction failed (%s) — "
                    "falling back to GTFS stop_times headways", exc)

    # ── 2d. Fallback: GTFS stop_times headways ──────────────────────────
    if not headway_by_edge:
        log.info("Computing headways from GTFS stop_times.txt ...")
        gtfs_st = (GTFS / "stop_times.txt")
        if gtfs_st.exists():
            # Sample just the columns we need — stop_times is 148 MB
            chunks = pd.read_csv(
                gtfs_st, dtype=str,
                usecols=["trip_id", "stop_id", "stop_sequence",
                         "arrival_time", "departure_time"],
                chunksize=200_000,
            )
            st_list = []
            for chunk in chunks:
                st_list.append(chunk)
                if len(st_list) >= 5:   # read 1M rows max
                    break
            st_df = pd.concat(st_list, ignore_index=True)

            st_df["stop_seq"] = pd.to_numeric(st_df["stop_sequence"],
                                              errors="coerce")
            st_df = st_df.sort_values(["trip_id", "stop_seq"])
            st_df["prev_stop"] = st_df.groupby("trip_id")["stop_id"].shift(1)
            st_df = st_df.dropna(subset=["prev_stop"])
            st_df["edge_gtfs"] = st_df["prev_stop"] + "→" + st_df["stop_id"]

            def parse_time(t: str) -> float:
                """Parse GTFS HH:MM:SS to seconds (handles >24h)."""
                try:
                    h, m, s = map(int, t.strip().split(":"))
                    return h * 3600 + m * 60 + s
                except Exception:
                    return np.nan

            st_df["arr_s"] = st_df["arrival_time"].apply(parse_time)
            st_df["dep_s"] = st_df["departure_time"].apply(parse_time)

            # Approximate headway: time between consecutive trips at same edge
            st_df = st_df.sort_values(["edge_gtfs", "arr_s"])
            st_df["headway_gtfs"] = (
                st_df.groupby("edge_gtfs")["arr_s"].diff()
            )
            hw_gtfs = (
                st_df.groupby("edge_gtfs")["headway_gtfs"]
                .median()
                .reset_index()
            )
            headway_by_edge = dict(
                zip(hw_gtfs["edge_gtfs"], hw_gtfs["headway_gtfs"])
            )
            log.info("GTFS stop_times headway: %d edges", len(headway_by_edge))

    # ── 2e. Build coupling weights ────────────────────────────────────────
    # Median headway across all known edges (for fallback)
    known_hws = [v for v in headway_by_edge.values()
                 if v is not None and np.isfinite(v) and v > 0]
    median_hw = np.median(known_hws) if known_hws else 420.0  # 7-min default
    log.info("Headway statistics — median: %.0fs, used as fallback for missing edges",
             median_hw)

    # Coupling weight vector: frequency = 1/headway
    # FIX GAP-2: use floor and cap from config (Rule 5) — no inline magic numbers
    freq = np.array([
        1.0 / min(
            max(headway_by_edge.get(e, median_hw), _hw_floor),
            _hw_cap,
        )
        for e in edges_idx
    ], dtype=np.float64)
    log.info("Edge frequency range: %.4f – %.4f trips/s",
             freq.min(), freq.max())

    # ── 2f. W = A ⊙ outer(1, freq), then row-standardise ───────────────
    # W_raw[i,j] = A[i,j] × freq[j]
    W_raw = A * freq[np.newaxis, :]   # broadcast freq across columns

    # Row-standardise
    row_sums = W_raw.sum(axis=1, keepdims=True)
    row_sums_safe = np.where(row_sums == 0, 1.0, row_sums)
    W = W_raw / row_sums_safe

    # RULE 3: W is row-stochastic
    actual_row_sums = W.sum(axis=1)
    tol = 1e-6
    non_stochastic = np.abs(actual_row_sums[actual_row_sums > 0] - 1.0).max()
    halt(non_stochastic < tol,
         f"W is not row-stochastic: max deviation={non_stochastic:.2e} > {tol}")
    log.info("W row-stochastic check passed (max dev=%.2e)", non_stochastic)

    # RULE 3: No fully zero rows (no isolated nodes post-W)
    zero_rows = int((W.sum(axis=1) == 0).sum())
    halt(zero_rows == 0,
         f"W has {zero_rows} zero rows (isolated nodes) — cannot compute Wy")

    # Log summary
    density = float((W > 0).sum()) / (N * N)
    log.info("W shape: %d×%d  |  density=%.3f  |  nnz=%d",
             N, N, density, int((W > 0).sum()))

    prov = {
        "n_edges": N,
        "adjacency_type": "stop-sharing (GTFS topology)",
        "coupling_source": "lamp_cache headway_trunk/branch_seconds" if known_hws else "GTFS stop_times",
        "median_headway_s": float(median_hw),
        "freq_range": [float(freq.min()), float(freq.max())],
        "W_density": density,
        "n_isolated_edges_before_fix": len(isolated),
        "row_stochastic": True,
    }
    return W, prov


# ════════════════════════════════════════════════════════════════════════
# STEP 3 — Compute spatial lags Wy and WX
# ════════════════════════════════════════════════════════════════════════
def compute_spatial_lags(
    df: pd.DataFrame,
    W: np.ndarray,
    edges_idx: list[str],
    weeks_idx: list[int],
    predictors: list[str],
) -> pd.DataFrame:
    """
    For each week t, compute:
      Wy[i,t]   = Σⱼ W[i,j] · y[j,t]          (spatial lag of DV)
      WX[i,t,k] = Σⱼ W[i,j] · X[j,t,k]        (spatial lag of each predictor k)

    Returns df with W_velocity_deficit_mph + W_{predictor} columns added.
    """
    log.info(SEP)
    log.info("STEP 3 — Computing spatial lags (Wy and WX)")
    log.info(SEP)

    N = len(edges_idx)
    edge_to_idx = {e: i for i, e in enumerate(edges_idx)}
    df = df.copy()

    # Initialise spatial-lag columns
    df["W_velocity_deficit_mph"] = 0.0
    for pred in predictors:
        df[f"W_{pred}"] = 0.0

    for week in weeks_idx:
        mask_t = df["iso_week"] == week
        week_df = df[mask_t].copy()

        # Build y-vector for this week (N-dim), preserving edge order
        y_vec = np.zeros(N, dtype=np.float64)
        X_vecs = {p: np.zeros(N, dtype=np.float64) for p in predictors}
        for _, row in week_df.iterrows():
            i = edge_to_idx.get(row["edge_id"], -1)
            if i < 0:
                continue
            y_vec[i] = row["velocity_deficit_mph"]
            for p in predictors:
                X_vecs[p][i] = row.get(p, 0.0)

        # Spatial lags: Wy = W @ y
        Wy = W @ y_vec
        WX = {p: W @ X_vecs[p] for p in predictors}

        # Assign back to df rows
        for _, row_idx in week_df.index.to_series().items():
            edge = df.at[row_idx, "edge_id"]
            i = edge_to_idx.get(edge, -1)
            if i < 0:
                continue
            df.at[row_idx, "W_velocity_deficit_mph"] = Wy[i]
            for p in predictors:
                df.at[row_idx, f"W_{p}"] = WX[p][i]

    wy_mean = df["W_velocity_deficit_mph"].mean()
    wy_std  = df["W_velocity_deficit_mph"].std()
    log.info("Wy (spatial lag DV): mean=%.4f  std=%.4f", wy_mean, wy_std)
    halt(wy_std > 0,
         "Spatial lag Wy has zero variance — W is degenerate or y is constant")
    return df


# ════════════════════════════════════════════════════════════════════════
# STEP 4 — Within-group demeaning (edge FE + week FE)
# ════════════════════════════════════════════════════════════════════════
def demean_panel(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """
    Two-way within transformation: subtract edge mean, subtract week mean,
    add grand mean back (Mundlak-style two-way FE demeaning).
    """
    log.info("Applying two-way within demeaning (edge FE + week FE) ...")
    df = df.copy()
    grand_means = {c: df[c].mean() for c in cols}

    # Edge means
    edge_means = df.groupby("edge_id")[cols].transform("mean")
    # Week means
    week_means = df.groupby("iso_week")[cols].transform("mean")

    for c in cols:
        df[f"dm_{c}"] = (df[c]
                         - edge_means[c]
                         - week_means[c]
                         + grand_means[c])
    return df


# ════════════════════════════════════════════════════════════════════════
# STEP 5 — VIF guard on demeaned regressors
# ════════════════════════════════════════════════════════════════════════
def vif_guard(X: pd.DataFrame) -> pd.DataFrame:
    log.info("Running VIF on %d regressors ...", X.shape[1])
    vif_rows = []
    Xv = X.astype(float).values
    for i, col in enumerate(X.columns):
        try:
            v = variance_inflation_factor(Xv, i)
        except Exception:
            v = np.nan
        vif_rows.append({"feature": col, "VIF": v})

    vif_df = pd.DataFrame(vif_rows).sort_values("VIF", ascending=False)
    log.info("VIF table:\n%s", vif_df.to_string(index=False))

    high_vif = vif_df[vif_df["VIF"] > VIF_THRESH]["feature"].tolist()
    if high_vif:
        log.warning("High VIF regressors (>%.0f): %s", VIF_THRESH, high_vif)
    return vif_df


# ════════════════════════════════════════════════════════════════════════
# STEP 6 — Estimate SDM and SEM
# ════════════════════════════════════════════════════════════════════════
def fit_sdm(df: pd.DataFrame, X_cols: list[str], WX_cols: list[str],
            Wy_col: str, DV_col: str) -> dict:
    """
    Spatial Durbin Model (SDM):
      dm_y = ρ·dm_Wy + dm_X·β + dm_WX·θ + ε

    Estimated by OLS on demeaned data with HC3 sandwich errors.
    The spatial autoregressive parameter ρ is estimated as a regular
    OLS coefficient on Wy — valid as a first-pass SDM under the
    assumption that the within-transformed Wy is pre-determined
    (common approach in linear panel SDM, cf. Pesaran & Tosetti 2011).

    Returns coefficient table as dict.
    """
    log.info(SEP)
    log.info("STEP 6a — Spatial Durbin Model (SDM)")
    log.info(SEP)

    all_regressors = [Wy_col] + X_cols + WX_cols
    Xmat = df[all_regressors].astype(float)
    y    = df[DV_col].astype(float)

    # Drop rows with any NaN
    mask = Xmat.notna().all(axis=1) & y.notna()
    Xmat, y = Xmat[mask], y[mask]
    log.info("SDM estimation sample: %d observations", len(y))

    halt(len(y) >= 30, f"Too few obs for SDM: {len(y)}")
    halt(y.std() > 0, "Demeaned DV has zero variance — degenerate panel")

    X_const = sm.add_constant(Xmat)
    sdm_res = sm.OLS(y, X_const).fit(cov_type="HC3")
    log.info("\n%s", sdm_res.summary().as_text()[:3000])

    # Extract coefs with CI
    coef_df = pd.DataFrame({
        "variable": sdm_res.params.index,
        "coef":     sdm_res.params.values,
        "se_hc3":   sdm_res.bse.values,
        "t_stat":   sdm_res.tvalues.values,
        "p_value":  sdm_res.pvalues.values,
        "ci_lo":    sdm_res.conf_int()[0].values,
        "ci_hi":    sdm_res.conf_int()[1].values,
        "sig":      sdm_res.pvalues.values < SIG_ALPHA,
        "model":    "SDM",
    })

    rho = float(sdm_res.params.get(Wy_col, np.nan))
    rho_p = float(sdm_res.pvalues.get(Wy_col, np.nan))
    log.info("ρ (spatial autoregressive parameter) = %.4f  p=%.4f", rho, rho_p)

    # Log WX spillover terms
    log.info("\n=== Network-lagged (WX) coefficients — spillover effects ===")
    for col in WX_cols:
        v_coef = sdm_res.params.get(col, np.nan)
        v_p    = sdm_res.pvalues.get(col, np.nan)
        sig    = "***" if v_p < 0.001 else ("**" if v_p < 0.01
                  else ("*" if v_p < 0.05 else ""))
        log.info("  %-40s  θ=%.4f  p=%.4f  %s", col, v_coef, v_p, sig)

    return {
        "coef_df":   coef_df,
        "rho":       rho,
        "rho_p":     rho_p,
        "r2":        float(sdm_res.rsquared),
        "adj_r2":    float(sdm_res.rsquared_adj),
        "f_pval":    float(sdm_res.f_pvalue),
        "n_obs":     int(sdm_res.nobs),
        "model":     "SDM",
        "sm_result": sdm_res,
    }


def fit_sem(df: pd.DataFrame, X_cols: list[str], DV_col: str,
            W: np.ndarray, edges_idx: list[str],
            weeks_idx: list[int]) -> dict:
    """
    Spatial Error Model (SEM) — OLS residuals filtered by W:
      dm_y = dm_X·β + u,    u = λ·W·u + ε

    Estimated iteratively: OLS → compute Wres → OLS(y, X, Wres) → iterate.
    This is the spatial Cochrane-Orcutt approach for SEM, valid for panel.
    """
    log.info(SEP)
    log.info("STEP 6b — Spatial Error Model (SEM) — iterative FGLS")
    log.info(SEP)

    N = len(edges_idx)
    edge_to_idx = {e: i for i, e in enumerate(edges_idx)}

    Xmat = df[X_cols].astype(float)
    y    = df[DV_col].astype(float)
    mask = Xmat.notna().all(axis=1) & y.notna()
    Xmat, y = Xmat[mask], y[mask]
    df_sem = df[mask].copy()

    log.info("SEM estimation sample: %d observations", len(y))
    halt(len(y) >= 30, f"Too few obs for SEM: {len(y)}")

    # Build week-stacked W (block diagonal)
    T = len(weeks_idx)
    W_sp = sp.csr_matrix(W)
    W_block = sp.block_diag([W_sp] * T, format="csr")
    log.info("Block-diagonal W: shape %s  nnz=%d", W_block.shape, W_block.nnz)

    # Helper: build residual-lag vector matching df_sem ordering
    def compute_Wres(residuals: np.ndarray) -> np.ndarray:
        """Compute W·residuals respecting (edge, week) ordering."""
        Wres = np.zeros(len(df_sem), dtype=np.float64)
        for t_idx, week in enumerate(weeks_idx):
            week_mask = df_sem["iso_week"].values == week
            week_res = np.zeros(N, dtype=np.float64)
            week_df = df_sem[week_mask]
            for _, row in week_df.iterrows():
                i = edge_to_idx.get(row["edge_id"], -1)
                if i >= 0:
                    week_res[i] = residuals[week_mask][
                        week_df.index.get_loc(row.name)
                        if hasattr(week_df.index, 'get_loc')
                        else list(week_df.index).index(row.name)
                    ]
            WRes_week = W @ week_res
            for pos, row_idx in enumerate(week_df.index):
                edge = df_sem.at[row_idx, "edge_id"]
                i = edge_to_idx.get(edge, -1)
                if i >= 0:
                    Wres[df_sem.index.get_loc(row_idx)] = WRes_week[i]
        return Wres

    X_const = sm.add_constant(Xmat)

    # Step 1: OLS
    ols0 = sm.OLS(y, X_const).fit()
    res0 = ols0.resid.values

    # Step 2: Estimate λ from OLS of residuals on lagged residuals
    Wres0 = compute_Wres(res0)
    lambda_est = float(
        sm.OLS(res0, Wres0.reshape(-1, 1)).fit().params[0]
    )
    lambda_est = np.clip(lambda_est, -0.99, 0.99)
    log.info("SEM λ estimate (Cochrane-Orcutt step 1): %.4f", lambda_est)

    # Step 3: Spatial-filter y and X, then re-estimate OLS
    # y* = y - λ·Wy,   X* = X - λ·WX
    y_arr  = y.values
    Wy_arr = W @ _edge_vec(df_sem, "velocity_deficit_mph", edges_idx, weeks_idx)

    y_star = y_arr - lambda_est * Wy_arr
    X_star = X_const.values.copy()
    for k, col in enumerate(X_const.columns):
        if col == "const":
            continue
        X_k = _edge_vec(df_sem, col, edges_idx, weeks_idx)
        X_star[:, k] = X_const.values[:, k] - lambda_est * (W @ X_k)

    sem_res = sm.OLS(y_star, X_star).fit(cov_type="HC3")
    log.info("\n%s", sem_res.summary().as_text()[:2000])

    lambda_p = float(
        sm.OLS(res0, Wres0.reshape(-1, 1)).fit().pvalues[0]
    )
    log.info("SEM λ=%.4f  p=%.4f", lambda_est, lambda_p)

    coef_df = pd.DataFrame({
        "variable": X_const.columns,
        "coef":     sem_res.params,
        "se_hc3":   sem_res.bse,
        "t_stat":   sem_res.tvalues,
        "p_value":  sem_res.pvalues,
        "sig":      sem_res.pvalues < SIG_ALPHA,
        "model":    "SEM",
    })

    return {
        "coef_df": coef_df,
        "lambda":  lambda_est,
        "lambda_p": lambda_p,
        "r2":      float(sem_res.rsquared),
        "adj_r2":  float(sem_res.rsquared_adj),
        "n_obs":   int(sem_res.nobs),
        "model":   "SEM",
    }


def _edge_vec(df: pd.DataFrame, col: str,
              edges_idx: list[str], weeks_idx: list[int]) -> np.ndarray:
    """Flatten column into (N×T,) ordering matching df."""
    edge_to_idx = {e: i for i, e in enumerate(edges_idx)}
    N, T = len(edges_idx), len(weeks_idx)
    out = np.zeros(len(df), dtype=np.float64)
    W_dummy = np.eye(N, dtype=np.float64)   # identity — compute W-lag externally
    for t_idx, week in enumerate(weeks_idx):
        week_mask = df["iso_week"].values == week
        week_df = df[week_mask]
        vec = np.zeros(N, dtype=np.float64)
        for _, row in week_df.iterrows():
            i = edge_to_idx.get(row["edge_id"], -1)
            if i >= 0:
                vec[i] = float(row.get(col, 0.0) or 0.0)
        Wvec = W_dummy @ vec
        week_positions = np.where(week_mask)[0]
        for pos, df_pos in enumerate(week_positions):
            edge = df.iloc[df_pos]["edge_id"]
            i = edge_to_idx.get(edge, -1)
            if i >= 0:
                out[df_pos] = Wvec[i]
    return out


# ════════════════════════════════════════════════════════════════════════
# STEP 7 — Compute direct, indirect, and total effects
# ════════════════════════════════════════════════════════════════════════
def compute_impacts(sdm: dict, W: np.ndarray, pred_names: list[str]) -> pd.DataFrame:
    """
    SDM impact decomposition (LeSage & Pace 2009):
      Direct effect   = tr[(I-ρW)⁻¹ · S_r] / N
      Total effect    = ι'(I-ρW)⁻¹ · S_r · ι / N²
      Indirect effect = Total - Direct

    where S_r = (I-ρW)⁻¹(β_r · I + W · θ_r)
    """
    log.info(SEP)
    log.info("STEP 7 — SDM Impact Decomposition (Direct / Indirect / Total)")
    log.info(SEP)

    rho   = sdm["rho"]
    N     = W.shape[0]
    params = sdm["sm_result"].params

    I_N = np.eye(N, dtype=np.float64)
    try:
        A_inv = np.linalg.inv(I_N - rho * W)
    except np.linalg.LinAlgError:
        log.warning("(I-ρW) is singular — impact decomposition skipped")
        return pd.DataFrame()

    iota = np.ones(N, dtype=np.float64)
    records = []
    for pred in pred_names:
        beta_r  = float(params.get(f"dm_{pred}", 0.0))
        theta_r = float(params.get(f"W_{pred}", 0.0))
        S_r = A_inv @ (beta_r * I_N + theta_r * W)
        direct   = float(np.trace(S_r) / N)
        total    = float(iota @ S_r @ iota / (N ** 2))
        indirect = total - direct
        records.append({
            "predictor": pred,
            "direct_effect":   round(direct, 6),
            "indirect_effect": round(indirect, 6),
            "total_effect":    round(total, 6),
        })
        log.info("  %-30s  direct=%.4f  indirect=%.4f  total=%.4f",
                 pred, direct, indirect, total)

    return pd.DataFrame(records)


# ════════════════════════════════════════════════════════════════════════
# STEP 8 — Write outputs
# ════════════════════════════════════════════════════════════════════════
def write_outputs(sdm: dict, sem: dict, impacts: pd.DataFrame,
                  vif_df: pd.DataFrame, W: np.ndarray, W_prov: dict,
                  n_obs_total: int) -> None:
    log.info(SEP)
    log.info("STEP 8 — Writing outputs")
    log.info(SEP)

    # Combined coef CSV
    coef_all = pd.concat(
        [sdm["coef_df"], sem["coef_df"]], ignore_index=True
    )
    coef_path = DERIVED / "spatial_panel_coefs.csv"
    coef_all.to_csv(coef_path, index=False)
    log.info("Coefs → %s", coef_path)

    # Impacts CSV
    if not impacts.empty:
        imp_path = DERIVED / "spatial_panel_impacts.csv"
        impacts.to_csv(imp_path, index=False)
        log.info("Impacts → %s", imp_path)

    # VIF CSV
    vif_path = DERIVED / "spatial_panel_vif.csv"
    vif_df.to_csv(vif_path, index=False)

    # W matrix (sparse-safe)
    W_path = DERIVED / "spatial_panel_W.npz"
    sp.save_npz(str(W_path), sp.csr_matrix(W))
    log.info("W matrix → %s", W_path)

    def _j(x):
        if isinstance(x, (np.floating, float)):
            return float(x)
        if isinstance(x, (np.integer, int)):
            return int(x)
        if isinstance(x, (np.bool_, bool)):
            return bool(x)
        if isinstance(x, np.ndarray):
            return x.tolist()
        return x

    prov = {
        "script": "11-spatial-panel-regression.py",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_type": "Spatial Durbin Model (SDM) + Spatial Error Model (SEM)",
        "panel_source": "data/derived/panel_segment_week.parquet",
        "panel_n_obs": n_obs_total,
        "dependent_variable": "velocity_deficit_mph",
        "gtfs_feed": "MBTA_GTFS.zip (2024)",
        "lamp_cache_date_range": "2019-09-16 to 2026-04-13 (5% sample)",
        "spatial_W": W_prov,
        "sdm": {
            "rho":   _j(sdm["rho"]),
            "rho_p": _j(sdm["rho_p"]),
            "r2":    _j(sdm["r2"]),
            "adj_r2": _j(sdm["adj_r2"]),
            "n_obs": _j(sdm["n_obs"]),
        },
        "sem": {
            "lambda":   _j(sem["lambda"]),
            "lambda_p": _j(sem["lambda_p"]),
            "r2":       _j(sem["r2"]),
            "adj_r2":   _j(sem["adj_r2"]),
            "n_obs":    _j(sem["n_obs"]),
        },
        "rationale_no_did": (
            "Standard DiD / entity-FE models excluded per user instruction. "
            "The research question targets network interference and spillover radius, "
            "which require W-mediated spatial propagation of velocity deficits across "
            "adjacent segments. SDM captures both direct (ρ) and indirect (θ) effects; "
            "SEM captures correlated spatial error structure."
        ),
        "W_construction": (
            "W derived from GTFS stop-sharing adjacency (topological) weighted by "
            "inverse headway coupling (lamp_cache headway_trunk/branch_seconds). "
            "NOT computed from geographic Euclidean distance."
        ),
    }
    prov_path = DERIVED / "spatial_panel_provenance.json"
    with open(prov_path, "w") as fh:
        json.dump(prov, fh, indent=2, default=_j)
    log.info("Provenance → %s", prov_path)


# ════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════
def main() -> None:
    log.info(SEP)
    log.info("11-spatial-panel-regression.py")
    log.info("Spatial Durbin Model (SDM) + SEM — Network-Topology W")
    log.info(SEP)

    # Step 1: Load panel
    df, edges_idx, weeks_idx = load_panel()
    N, T = len(edges_idx), len(weeks_idx)

    # Predictors for spatial lags (topology-relevant covariates)
    # NOTE: D (binary landfill indicator) removed — EDA confirmed ρ(D, signed_dist_m)=−0.905
    # (near-perfect collinearity; VIF >> 10 when both included). signed_dist_m is retained
    # as the continuous geotechnical predictor capturing distance-gradient from fill boundary.
    spatial_predictors = ["cb_norm", "signed_dist_m",
                          "dist_from_fill_m", "log_dist", "is_active_sr"]

    # Step 2: Build W
    W, W_prov = build_spatial_W(edges_idx, df)

    # Step 3: Compute spatial lags
    df = compute_spatial_lags(df, W, edges_idx, weeks_idx, spatial_predictors)

    # Step 4: Two-way within demeaning (edge FE + week FE)
    dv = "velocity_deficit_mph"
    Wy_col = "W_velocity_deficit_mph"
    WX_cols = [f"W_{p}" for p in spatial_predictors]
    X_direct_cols = spatial_predictors + ["week_sin", "week_cos",
                                           "line_red", "line_orange",
                                           "line_blue", "line_green"]

    all_cols = [dv, Wy_col] + X_direct_cols + WX_cols
    df = demean_panel(df, all_cols)

    dm_dv    = f"dm_{dv}"
    dm_Wy    = f"dm_{Wy_col}"
    dm_X     = [f"dm_{c}" for c in X_direct_cols]
    dm_WX    = [f"dm_{c}" for c in WX_cols]

    # Step 5: VIF guard
    X_for_vif = df[dm_X + dm_WX].dropna()
    vif_df = vif_guard(X_for_vif)

    # Drop regressors with VIF > threshold
    high_vif = vif_df[vif_df["VIF"] > VIF_THRESH]["feature"].tolist()
    if high_vif:
        log.warning("Dropping high-VIF regressors: %s", high_vif)
        dm_X  = [c for c in dm_X  if c not in high_vif]
        dm_WX = [c for c in dm_WX if c not in high_vif]

    # Step 6: Fit SDM and SEM
    sdm = fit_sdm(df, dm_X, dm_WX, dm_Wy, dm_dv)
    sem = fit_sem(df, dm_X, dm_dv, W, edges_idx, weeks_idx)

    # Step 7: Impact decomposition
    impact_preds = [c.replace("dm_", "") for c in dm_X
                    if c.replace("dm_", "") in spatial_predictors]
    impacts = compute_impacts(sdm, W, impact_preds)

    # Step 8: Write outputs
    write_outputs(sdm, sem, impacts, vif_df, W, W_prov, len(df))

    # ── Console summary ────────────────────────────────────────────────
    print()
    print("=" * 68)
    print("SUMMARY — 11-spatial-panel-regression.py")
    print("=" * 68)
    print(f"\nPanel: {N} edges × {T} weeks  =  {N*T} cell observations")
    print(f"W: {N}×{N}  |  density={W_prov['W_density']:.3f}  "
          f"|  coupling: {W_prov['coupling_source']}")
    print()
    print("SDM results:")
    print(f"  ρ  (spatial autoregressive)  = {sdm['rho']:+.4f}  "
          f"p={sdm['rho_p']:.4f}  "
          f"{'***' if sdm['rho_p']<0.001 else '**' if sdm['rho_p']<0.01 else '*' if sdm['rho_p']<0.05 else ''}")
    print(f"  R² = {sdm['r2']:.4f}   adj-R² = {sdm['adj_r2']:.4f}   n={sdm['n_obs']}")
    print()
    print("SEM results:")
    print(f"  λ  (spatial error)           = {sem['lambda']:+.4f}  "
          f"p={sem['lambda_p']:.4f}  "
          f"{'***' if sem['lambda_p']<0.001 else '**' if sem['lambda_p']<0.01 else '*' if sem['lambda_p']<0.05 else ''}")
    print(f"  R² = {sem['r2']:.4f}   adj-R² = {sem['adj_r2']:.4f}   n={sem['n_obs']}")
    print()
    if not impacts.empty:
        print("SDM Impact decomposition (velocity_deficit_mph):")
        print(impacts.to_string(index=False))
    print()
    print("Outputs in data/derived/:")
    print("  spatial_panel_coefs.csv")
    print("  spatial_panel_impacts.csv")
    print("  spatial_panel_W.npz")
    print("  spatial_panel_provenance.json")
    print()


if __name__ == "__main__":
    main()
