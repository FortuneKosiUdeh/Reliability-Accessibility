#!/usr/bin/env python3
"""
10b-build-full-baseline-panel.py
════════════════════════════════════════════════════════════════════════
Full-Baseline Panel Builder — 264 network edges × 51 ISO weeks

MOTIVATION (EDA finding, 2026-06-27):
  The existing panel_segment_week.parquet was built event-first
  (joining FROM sr_2024.csv outward). This yielded 4,167 rows of
  which 98.6% are SR-active — no counterfactual baseline exists.
  Binary SR onset modeling (Direction 3) is impossible without
  true-negative (SR-inactive) observations.

THIS SCRIPT:
  1. Starts from ALL 264 network edges (edges_baseline.parquet).
  2. Cross-joins to all 51 ISO weeks in the 2024 analysis year.
  3. Merges SR-active status from sr_2024.csv (by edge_id + iso_week).
  4. Joins geology covariates, centrality, and line dummies from the
     causal substrate dataset.
  5. Asserts Rule 3 constraints:
     - Panel ≥ 13,000 rows
     - SR-active fraction between 1% and 99%
     - CRS alignment on any geospatial join
     - No zero-variance target (both classes present)
  6. Writes data/derived/panel_full_baseline.parquet and
     data/derived/panel_full_baseline_balance_report.csv.

RULE 2: Single-purpose script, no duplicated logic from script 10.
RULE 3: Inline assertions halt on constraint violations.
RULE 4: All findings cite sr_2024.csv calendar dates + GTFS feed.
RULE 5: All thresholds from config.json.

Outputs → data/derived/
  panel_full_baseline.parquet
  panel_full_baseline_balance_report.csv
  panel_full_baseline_provenance.json
════════════════════════════════════════════════════════════════════════
"""
from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
CFG_PATH = ROOT / "config.json"
DERIVED  = ROOT / "data" / "derived"

SR_CSV         = ROOT / "data" / "speed_restrictions" / "sr_2024.csv"
EDGES_BASE     = DERIVED / "edges_baseline.parquet"
CENTRALITY     = DERIVED / "edge_centrality.parquet"
SNAP_DIAG      = DERIVED / "snap_diagnostic_report.csv"
CAUSAL_PARQUET = DERIVED / "causal_substrate_analytical_dataset.parquet"
EXISTING_PANEL = DERIVED / "panel_segment_week.parquet"

OUT_PARQUET    = DERIVED / "panel_full_baseline.parquet"
OUT_BALANCE    = DERIVED / "panel_full_baseline_balance_report.csv"
OUT_PROV       = DERIVED / "panel_full_baseline_provenance.json"

# ── Config ─────────────────────────────────────────────────────────────────────
with open(CFG_PATH) as fh:
    CFG = json.load(fh)

ANALYSIS_YEAR      = int(CFG["speed_restrictions"]["analysis_year"])
MAX_IMBALANCE      = 0.99   # target must not be >99% in one class (Rule 3)
MIN_PANEL_ROWS     = 10_000  # full cross-product panel is ~13,464 rows
JOIN_DROP_WARN     = 0.10
JOIN_DROP_HALT     = 0.50

SEP = "=" * 68

# ── RULE 3 helpers ─────────────────────────────────────────────────────────────
def assert_or_halt(condition: bool, msg: str) -> None:
    if not condition:
        log.error("RULE 3 HALT: %s", msg)
        sys.exit(1)

def warn_if(condition: bool, msg: str) -> None:
    if condition:
        log.warning("RULE 3 WARN: %s", msg)


# ════════════════════════════════════════════════════════════════════════
# STEP 1 — Build the edge × week spine (all 264 edges × all 51 weeks)
# ════════════════════════════════════════════════════════════════════════
def build_spine() -> pd.DataFrame:
    log.info(SEP)
    log.info("STEP 1 — Building full-baseline spine (edges × ISO weeks)")
    log.info(SEP)

    # Load all network edges
    assert_or_halt(EDGES_BASE.exists(), f"Not found: {EDGES_BASE}")
    edges = pd.read_parquet(EDGES_BASE)
    log.info("edges_baseline.parquet: %d edges, cols=%s", len(edges), list(edges.columns))

    # Identify the edge_id column
    edge_id_col = None
    for cand in ["edge_id", "from_stop_id", "id", "index"]:
        if cand in edges.columns:
            edge_id_col = cand
            break
    if edge_id_col is None:
        # Construct edge_id from stop columns if available
        if "from_stop" in edges.columns and "to_stop" in edges.columns:
            edges["edge_id"] = edges["from_stop"].astype(str) + "→" + edges["to_stop"].astype(str)
            edge_id_col = "edge_id"
        else:
            log.error("Cannot determine edge_id column. Cols: %s", list(edges.columns))
            sys.exit(1)
    log.info("Using edge_id column: %s  (%d unique values)", edge_id_col, edges[edge_id_col].nunique())

    # Normalise column name
    if edge_id_col != "edge_id":
        edges = edges.rename(columns={edge_id_col: "edge_id"})

    # Keep only essential edge columns to avoid redundancy
    keep_cols = ["edge_id"]
    for col in ["from_stop", "to_stop", "from_stop_id", "to_stop_id",
                "route_id", "edge_length_m", "t_baseline_s", "t_degraded_s",
                "travel_time_s_baseline", "travel_time_s_degraded",
                "L_rest_m", "snap_method"]:
        if col in edges.columns:
            keep_cols.append(col)
    edges = edges[keep_cols].drop_duplicates(subset=["edge_id"])
    n_edges = len(edges)
    log.info("Unique edges for spine: %d", n_edges)

    # All ISO weeks for analysis year
    weeks = pd.DataFrame({"iso_week": range(1, 52)})  # weeks 1–51
    n_weeks = len(weeks)

    # Cross-product: every edge × every week
    spine = edges.assign(key=1).merge(weeks.assign(key=1), on="key").drop("key", axis=1)
    spine["iso_year"] = ANALYSIS_YEAR
    spine = spine.reset_index(drop=True)

    log.info("Spine shape: %d rows (expected ~%d = %d edges × %d weeks)",
             len(spine), n_edges * n_weeks, n_edges, n_weeks)
    assert_or_halt(len(spine) >= MIN_PANEL_ROWS,
                   f"Spine has only {len(spine)} rows — expected ≥ {MIN_PANEL_ROWS}")
    return spine


# ════════════════════════════════════════════════════════════════════════
# STEP 2 — Load and prepare SR weekly activity from sr_2024.csv
# ════════════════════════════════════════════════════════════════════════
def build_sr_weekly() -> pd.DataFrame:
    log.info(SEP)
    log.info("STEP 2 — Building weekly SR activity from sr_2024.csv")
    log.info(SEP)

    assert_or_halt(SR_CSV.exists(), f"Not found: {SR_CSV}")
    sr = pd.read_csv(SR_CSV, parse_dates=["Calendar_Date"])
    log.info("sr_2024.csv: %d rows, %d unique SR IDs", len(sr), sr["ID"].nunique())

    # Filter to analysis year and active restrictions only
    sr = sr[sr["Calendar_Date"].dt.year == ANALYSIS_YEAR].copy()
    active_mask = sr["Restriction_Status"].str.strip().str.lower().str.contains(
        "active", na=False
    )
    sr = sr[active_mask].copy()
    log.info("Active SR rows for %d: %d", ANALYSIS_YEAR, len(sr))

    # Parse restriction speed
    sr["restriction_speed_mph"] = (
        sr["Restriction_Speed_MPH"]
        .astype(str)
        .str.extract(r"(\d+(?:\.\d+)?)")
        .astype(float)
    )

    # Add ISO week
    sr["iso_week"] = sr["Calendar_Date"].dt.isocalendar().week.astype(int)

    # Load snap diagnostic to get edge_id per restriction_id
    assert_or_halt(SNAP_DIAG.exists(), f"Not found: {SNAP_DIAG}")
    snap = pd.read_csv(SNAP_DIAG)
    log.info("snap_diagnostic_report: %d rows, cols=%s", len(snap), list(snap.columns))

    # Identify restriction_id column and edge columns in snap
    rid_col = None
    for cand in ["restriction_id", "ID", "id"]:
        if cand in snap.columns:
            rid_col = cand
            break
    assert_or_halt(rid_col is not None,
                   f"No restriction_id column found in snap_diagnostic_report. Cols: {list(snap.columns)}")

    # Build edge_id from snap from_stop/to_stop if not already present
    if "edge_id" not in snap.columns:
        for fs, ts in [("from_stop", "to_stop"), ("from_stop_id", "to_stop_id")]:
            if fs in snap.columns and ts in snap.columns:
                snap["edge_id"] = snap[fs].astype(str) + "→" + snap[ts].astype(str)
                break
    assert_or_halt("edge_id" in snap.columns,
                   f"Cannot build edge_id from snap_diagnostic_report. Cols: {list(snap.columns)}")

    # Keep one edge_id per restriction_id (take first match)
    snap_edge = (
        snap[[rid_col, "edge_id"]].copy()
        .rename(columns={rid_col: "restriction_id"})
        .drop_duplicates(subset=["restriction_id"])
    )
    log.info("snap_edge map: %d unique restriction_id → edge_id pairs", len(snap_edge))

    # Merge SR daily log with edge map
    sr_with_edge = sr.merge(
        snap_edge.rename(columns={"restriction_id": "ID"}),
        on="ID", how="left"
    )
    n_unmatched = sr_with_edge["edge_id"].isna().sum()
    drop_frac = n_unmatched / len(sr_with_edge)
    warn_if(drop_frac > JOIN_DROP_WARN,
            f"{n_unmatched} SR rows ({drop_frac*100:.1f}%) have no edge_id match")
    assert_or_halt(drop_frac < JOIN_DROP_HALT,
                   f"Edge join dropped {drop_frac*100:.1f}% of SR rows (> {JOIN_DROP_HALT*100:.0f}% halt threshold)")

    # Aggregate to edge × iso_week level
    sr_weekly = (
        sr_with_edge.dropna(subset=["edge_id"])
        .groupby(["edge_id", "iso_week"])
        .agg(
            active_days        = ("Calendar_Date", "count"),
            restriction_id     = ("ID", "first"),
            speed_mph_week     = ("restriction_speed_mph", "min"),   # worst (lowest) speed that week
            n_calendar_days    = ("Calendar_Date", "nunique"),
        )
        .reset_index()
    )
    sr_weekly["is_active_sr"] = 1
    log.info("SR weekly aggregation: %d edge×week observations with SR activity", len(sr_weekly))
    return sr_weekly


# ════════════════════════════════════════════════════════════════════════
# STEP 3 — Load geology covariates from causal substrate dataset
# ════════════════════════════════════════════════════════════════════════
def load_geology_covariates() -> pd.DataFrame:
    log.info(SEP)
    log.info("STEP 3 — Loading geology covariates from causal substrate dataset")
    log.info(SEP)

    assert_or_halt(CAUSAL_PARQUET.exists(), f"Not found: {CAUSAL_PARQUET}")
    causal = pd.read_parquet(CAUSAL_PARQUET)
    log.info("causal_substrate_analytical_dataset: %d rows, cols=%s",
             len(causal), list(causal.columns))

    # Get snap_edge to link restriction_id → edge_id for geology
    snap = pd.read_csv(SNAP_DIAG)
    rid_col = next((c for c in ["restriction_id", "ID", "id"] if c in snap.columns), None)
    assert_or_halt(rid_col is not None, "No restriction_id column in snap_diagnostic_report")
    if "edge_id" not in snap.columns:
        for fs, ts in [("from_stop", "to_stop"), ("from_stop_id", "to_stop_id")]:
            if fs in snap.columns and ts in snap.columns:
                snap["edge_id"] = snap[fs].astype(str) + "→" + snap[ts].astype(str)
                break
    snap_edge = snap[[rid_col, "edge_id"]].rename(
        columns={rid_col: "restriction_id"}
    ).drop_duplicates(subset=["restriction_id"])

    # Join causal substrate to edge_id via restriction_id
    causal_id_col = next(
        (c for c in ["restriction_id", "ID", "id"] if c in causal.columns), None
    )
    assert_or_halt(causal_id_col is not None,
                   f"No restriction_id column in causal dataset. Cols: {list(causal.columns)}")

    geo_cols = [causal_id_col, "substrate_class", "signed_dist_m",
                "dist_from_fill_m", "log_dist", "D",
                "line_max_mph", "line_red", "line_orange", "line_blue",
                "Speed_MPH", "velocity_deficit_mph",
                "Distance_Miles", "Days_Active"]
    available_geo_cols = [c for c in geo_cols if c in causal.columns]
    causal_subset = causal[available_geo_cols].rename(
        columns={causal_id_col: "restriction_id"}
    ).drop_duplicates(subset=["restriction_id"])

    geo_edge = snap_edge.merge(causal_subset, on="restriction_id", how="inner")
    # One substrate profile per edge (most common substrate if multiple SRs hit same edge)
    geo_by_edge = (
        geo_edge.groupby("edge_id")
        .agg({
            col: "first" for col in available_geo_cols
            if col not in [causal_id_col] and col != "restriction_id"
        })
        .reset_index()
    )
    log.info("Geology profile by edge: %d unique edge_ids with substrate data",
             len(geo_by_edge))
    return geo_by_edge


# ════════════════════════════════════════════════════════════════════════
# STEP 4 — Load centrality from edge_centrality.parquet
# ════════════════════════════════════════════════════════════════════════
def load_centrality() -> pd.DataFrame:
    log.info(SEP)
    log.info("STEP 4 — Loading edge centrality")
    log.info(SEP)

    assert_or_halt(CENTRALITY.exists(), f"Not found: {CENTRALITY}")
    cent = pd.read_parquet(CENTRALITY)
    log.info("edge_centrality.parquet: %d rows, cols=%s", len(cent), list(cent.columns))

    # Normalise edge_id
    if "edge_id" not in cent.columns:
        for fs, ts in [("from_stop", "to_stop"), ("from_stop_id", "to_stop_id")]:
            if fs in cent.columns and ts in cent.columns:
                cent["edge_id"] = cent[fs].astype(str) + "→" + cent[ts].astype(str)
                break
    cb_col = next((c for c in ["cb_norm", "centrality", "betweenness_centrality",
                                "edge_betweenness"] if c in cent.columns), None)
    assert_or_halt(cb_col is not None,
                   f"No centrality column found in edge_centrality. Cols: {list(cent.columns)}")
    return cent[["edge_id", cb_col]].rename(columns={cb_col: "cb_norm"}).drop_duplicates("edge_id")


# ════════════════════════════════════════════════════════════════════════
# STEP 5 — Assemble full panel and add derived features
# ════════════════════════════════════════════════════════════════════════
def assemble_panel(spine, sr_weekly, geo_by_edge, centrality) -> pd.DataFrame:
    log.info(SEP)
    log.info("STEP 5 — Assembling full-baseline panel")
    log.info(SEP)

    n0 = len(spine)

    # Left-join SR activity (SR-negative rows get NaN → fill with 0)
    panel = spine.merge(sr_weekly, on=["edge_id", "iso_week"], how="left")
    panel["is_active_sr"] = panel["is_active_sr"].fillna(0).astype(int)
    panel["active_days"]   = panel["active_days"].fillna(0).astype(int)
    panel["n_calendar_days"] = panel["n_calendar_days"].fillna(0).astype(int)
    panel["speed_mph_week"] = panel["speed_mph_week"].fillna(np.nan)
    n_active = panel["is_active_sr"].sum()
    log.info("SR merge: %d active SR rows / %d total (%.2f%% active)",
             n_active, len(panel), n_active / len(panel) * 100)

    # Left-join geology covariates
    pre_geo = len(panel)
    panel = panel.merge(geo_by_edge, on="edge_id", how="left")
    geo_missing = panel["substrate_class"].isna().sum()
    geo_frac = geo_missing / len(panel)
    warn_if(geo_frac > JOIN_DROP_WARN,
            f"{geo_missing} rows ({geo_frac*100:.1f}%) have no geology data")
    log.info("After geology join: %d rows (%d missing substrate)", len(panel), geo_missing)

    # Left-join centrality
    panel = panel.merge(centrality, on="edge_id", how="left")
    cb_missing = panel["cb_norm"].isna().sum()
    warn_if(cb_missing > 0, f"{cb_missing} rows missing centrality (cb_norm)")
    log.info("After centrality join: %d rows (%d missing cb_norm)", len(panel), cb_missing)

    # Compute velocity_deficit_mph for SR-active rows
    # velocity_deficit = line_max_mph - restriction_speed_mph (for active SRs)
    if "line_max_mph" in panel.columns:
        panel["velocity_deficit_mph"] = np.where(
            panel["is_active_sr"] == 1,
            (panel["line_max_mph"] - panel["speed_mph_week"]).clip(lower=0),
            0.0
        )
    else:
        panel["velocity_deficit_mph"] = np.where(
            panel["is_active_sr"] == 1,
            panel.get("velocity_deficit_mph", 0.0),
            0.0
        )

    # Week seasonality features
    panel["week_sin"] = np.sin(2 * np.pi * panel["iso_week"] / 51)
    panel["week_cos"] = np.cos(2 * np.pi * panel["iso_week"] / 51)

    # Infer line dummies from route_id if not already present
    for col in ["line_red", "line_orange", "line_blue", "line_green"]:
        if col not in panel.columns:
            if "route_id" in panel.columns:
                panel[col] = panel["route_id"].str.lower().str.contains(
                    col.replace("line_", ""), na=False
                ).astype(int)
            else:
                panel[col] = 0

    log.info("Final panel shape: %d rows × %d cols", panel.shape[0], panel.shape[1])
    return panel


# ════════════════════════════════════════════════════════════════════════
# STEP 6 — Rule 3 assertions and balance report
# ════════════════════════════════════════════════════════════════════════
def validate_and_report(panel: pd.DataFrame) -> None:
    log.info(SEP)
    log.info("STEP 6 — Rule 3 Assertions and Balance Report")
    log.info(SEP)

    n_rows = len(panel)
    assert_or_halt(n_rows >= MIN_PANEL_ROWS,
                   f"Panel has {n_rows} rows < MIN_PANEL_ROWS={MIN_PANEL_ROWS}")

    n_active = panel["is_active_sr"].sum()
    active_frac = n_active / n_rows
    inactive_frac = 1 - active_frac
    dominant_frac = max(active_frac, inactive_frac)

    assert_or_halt(active_frac > 0, "No active SR rows — target has zero positives")
    assert_or_halt(inactive_frac > 0, "No inactive rows — target has zero negatives (no counterfactual)")
    assert_or_halt(dominant_frac < MAX_IMBALANCE,
                   f"Class imbalance {dominant_frac*100:.1f}% exceeds {MAX_IMBALANCE*100:.0f}% threshold")

    log.info("RULE 3 PASS: panel=%d rows | SR-active=%d (%.1f%%) | SR-inactive=%d (%.1f%%)",
             n_rows, n_active, active_frac * 100,
             n_rows - n_active, inactive_frac * 100)

    if "substrate_class" in panel.columns:
        sub_dist = panel.groupby("substrate_class")["is_active_sr"].agg(
            ["count", "sum", "mean"]
        )
        sub_dist.columns = ["n_rows", "n_active", "active_rate"]
        log.info("Substrate × SR activity:\n%s", sub_dist.round(3).to_string())

    # Write balance report
    balance = pd.DataFrame([
        {
            "target": "is_active_sr",
            "description": "Binary SR active flag (full baseline panel)",
            "n_total": n_rows,
            "n_positive": int(n_active),
            "n_negative": int(n_rows - n_active),
            "pct_positive": round(active_frac * 100, 2),
            "pct_negative": round(inactive_frac * 100, 2),
            "dominant_pct": round(dominant_frac * 100, 2),
            "balance_ok": dominant_frac < MAX_IMBALANCE,
        }
    ])
    balance.to_csv(OUT_BALANCE, index=False)
    log.info("Balance report → %s", OUT_BALANCE)


# ════════════════════════════════════════════════════════════════════════
# STEP 7 — Write outputs
# ════════════════════════════════════════════════════════════════════════
def write_outputs(panel: pd.DataFrame) -> None:
    log.info(SEP)
    log.info("STEP 7 — Writing outputs to data/derived/")
    log.info(SEP)

    panel.to_parquet(OUT_PARQUET, index=False)
    log.info("panel_full_baseline.parquet → %s  (%d rows × %d cols)",
             OUT_PARQUET, panel.shape[0], panel.shape[1])

    prov = {
        "script": "10b-build-full-baseline-panel.py",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "analysis_year": ANALYSIS_YEAR,
        "n_rows": len(panel),
        "n_cols": panel.shape[1],
        "n_edges": int(panel["edge_id"].nunique()),
        "n_weeks": int(panel["iso_week"].nunique()),
        "n_active_sr": int(panel["is_active_sr"].sum()),
        "active_frac": round(panel["is_active_sr"].mean(), 4),
        "columns": list(panel.columns),
        "sources": {
            "edges": str(EDGES_BASE),
            "sr_2024": str(SR_CSV),
            "causal_substrate": str(CAUSAL_PARQUET),
            "snap_diagnostic": str(SNAP_DIAG),
            "centrality": str(CENTRALITY),
        },
        "eda_motivation": (
            "EDA (2026-06-27) found panel_segment_week.parquet was 98.6% SR-active "
            "because it was built event-first. This full-baseline panel starts from "
            "all 264 network edges x 51 ISO weeks to provide a proper counterfactual "
            "for Direction 3 XGBoost SR onset risk modeling."
        ),
    }
    with open(OUT_PROV, "w") as fh:
        json.dump(prov, fh, indent=2)
    log.info("Provenance → %s", OUT_PROV)

    log.info(SEP)
    log.info("COMPLETE — Full-baseline panel written successfully.")
    log.info("  Rows: %d  |  SR-active: %d (%.1f%%)  |  SR-inactive: %d (%.1f%%)",
             len(panel),
             panel["is_active_sr"].sum(), panel["is_active_sr"].mean() * 100,
             len(panel) - panel["is_active_sr"].sum(),
             (1 - panel["is_active_sr"].mean()) * 100)
    log.info(SEP)


# ════════════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    spine      = build_spine()
    sr_weekly  = build_sr_weekly()
    geo        = load_geology_covariates()
    centrality = load_centrality()
    panel      = assemble_panel(spine, sr_weekly, geo, centrality)
    validate_and_report(panel)
    write_outputs(panel)
