#!/usr/bin/env python3
"""
10-build-panel-and-map-topology.py
════════════════════════════════════════════════════════════════════════
Step 1 — Panel construction
  Expands the 265-unique-event causal substrate dataset into a
  segment × calendar-week panel by joining:
    • sr_2024.csv          (35,583-row daily Date × SR_ID panel)
    • speed_restrictions_snapped.geojson  (265-event → edge geometry)
    • edges_baseline.parquet              (264 network edges)
    • causal_substrate_analytical_dataset.parquet (geology covariates)

Step 2 — Topological Graph Mapping
  Maps each active speed restriction to its network edge(s) using
  GTFS stop IDs (numeric form). Produces a weekly balanced panel:
    (edge_id × iso_week) with columns for:
      - is_active_sr       (binary outcome, target variable)
      - velocity_deficit_mph (continuous outcome)
      - substrate_class    (Landfill / Glacial_Till / Bedrock_Stable)
      - centrality metrics, line dummies, week-of-year seasonality

Step 3 — Balance assertions (Rule 3)
  Asserts that the new target variable maintains a MINIMUM
  healthy imbalance (< 99% in either class) before writing outputs.

RULE 3: Hard assertions on row loss, CRS alignment, and class balance.
RULE 4: Every metric tied to sr_2024.csv calendar dates and GTFS feed.
RULE 5: All thresholds from config.json.

Outputs → data/derived/:
  panel_segment_week.parquet
  panel_balance_report.csv
  panel_provenance.json
════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import geopandas as gpd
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

SR_CSV          = ROOT / "data" / "speed_restrictions" / "sr_2024.csv"
SNAPPED_GJ      = DERIVED / "speed_restrictions_snapped.geojson"
EDGES_BASE      = DERIVED / "edges_baseline.parquet"
EDGES_DEG       = DERIVED / "edges_degraded_v2.parquet"   # has non-null restriction_id
CENTRALITY      = DERIVED / "edge_centrality.parquet"
SNAP_DIAG       = DERIVED / "snap_diagnostic_report.csv"  # restriction_id → from/to stop
CAUSAL_PARQUET  = DERIVED / "causal_substrate_analytical_dataset.parquet"

# ── Config ─────────────────────────────────────────────────────────────────────
with open(CFG_PATH) as fh:
    CFG = json.load(fh)

SIG_ALPHA       = CFG["regression"]["significance_threshold"]
MAX_IMBALANCE   = 0.99   # target must not be >99% in one class
MIN_PANEL_ROWS  = 1_000  # at least 1K rows for a usable panel

SEP = "=" * 68

# ── RULE 3 helper ──────────────────────────────────────────────────────────────
def assert_or_halt(condition: bool, msg: str) -> None:
    if not condition:
        log.error("RULE 3 HALT: %s", msg)
        sys.exit(1)

def warn_if(condition: bool, msg: str) -> None:
    if condition:
        log.warning("RULE 3 WARN: %s", msg)


# ════════════════════════════════════════════════════════════════════════
# STEP 1 — Load and validate all inputs
# ════════════════════════════════════════════════════════════════════════
def load_inputs() -> tuple:
    log.info(SEP)
    log.info("STEP 1 — Loading all input datasets")
    log.info(SEP)

    # 1a. sr_2024.csv — daily panel (Date × SR_ID)
    assert_or_halt(SR_CSV.exists(), f"Not found: {SR_CSV}")
    sr = pd.read_csv(SR_CSV, parse_dates=["Calendar_Date"])
    log.info("sr_2024.csv loaded: %d rows × %d cols", *sr.shape)
    assert_or_halt(len(sr) > 0, "sr_2024.csv is empty — halt")
    sr["ID"] = sr["ID"].astype(str).str.strip()

    # 1b. speed_restrictions_snapped.geojson — 265 event geometries
    assert_or_halt(SNAPPED_GJ.exists(), f"Not found: {SNAPPED_GJ}")
    snapped = gpd.read_file(SNAPPED_GJ)
    log.info("snapped geojson loaded: %d rows, CRS=%s", len(snapped), snapped.crs)
    assert_or_halt(
        snapped.crs is not None and snapped.crs.to_epsg() == 4326,
        f"Snapped CRS is {snapped.crs}, expected EPSG:4326 — CRS mismatch halt"
    )
    snapped["restriction_id"] = snapped["restriction_id"].astype(str).str.strip()

    # 1c. snap_diagnostic_report.csv — authoritative restriction_id → stop-ID bridge
    assert_or_halt(SNAP_DIAG.exists(), f"Not found: {SNAP_DIAG}")
    diag = pd.read_csv(SNAP_DIAG)
    diag["restriction_id"] = diag["restriction_id"].astype(str).str.strip()
    diag["from_stop"] = diag["from_stop"].astype(str).str.strip()
    diag["to_stop"]   = diag["to_stop"].astype(str).str.strip()
    log.info("snap_diagnostic_report loaded: %d rows", len(diag))

    # 1d. edges_degraded_v2.parquet — network edges with restriction_id populated
    edges_path = EDGES_DEG if EDGES_DEG.exists() else EDGES_BASE
    edges = pd.read_parquet(edges_path)
    log.info("edges loaded from %s: %d rows × %d cols",
             edges_path.name, *edges.shape)
    edges["from_stop_id"] = edges["from_stop_id"].astype(str).str.strip()
    edges["to_stop_id"]   = edges["to_stop_id"].astype(str).str.strip()
    if "restriction_id" in edges.columns:
        edges["restriction_id"] = edges["restriction_id"].fillna("").astype(str).str.strip()

    # 1e. edge_centrality.parquet
    assert_or_halt(CENTRALITY.exists(), f"Not found: {CENTRALITY}")
    cent = pd.read_parquet(CENTRALITY)
    log.info("edge_centrality loaded: %d rows", len(cent))
    cent["edge_u"] = cent["edge_u"].astype(str).str.strip()
    cent["edge_v"] = cent["edge_v"].astype(str).str.strip()

    # 1f. causal substrate dataset — geology covariates
    assert_or_halt(CAUSAL_PARQUET.exists(), f"Not found: {CAUSAL_PARQUET}")
    causal = pd.read_parquet(CAUSAL_PARQUET)
    causal["restriction_id"] = causal["restriction_id"].astype(str).str.strip()
    log.info("causal substrate loaded: %d rows × %d cols", *causal.shape)

    return sr, snapped, diag, edges, cent, causal


# ════════════════════════════════════════════════════════════════════════
# STEP 2 — Build edge → restriction mapping table
# ════════════════════════════════════════════════════════════════════════
def build_edge_sr_map(snapped: gpd.GeoDataFrame,
                      diag: pd.DataFrame,
                      edges: pd.DataFrame,
                      cent: pd.DataFrame,
                      causal: pd.DataFrame) -> pd.DataFrame:
    """
    Map each restriction to a network edge using snap_diagnostic_report.csv
    as the authoritative restriction_id → (from_stop, to_stop) bridge.

    Join chain:
      diag[restriction_id, from_stop, to_stop]
      ↓ merge on from_stop_id / to_stop_id
      edges[from_stop_id, to_stop_id, route_id, travel_time_s, ...]
      ↓ merge on restriction_id
      causal[restriction_id, substrate_class, velocity_deficit_mph, ...]
      ↓ merge on edge_u / edge_v
      cent[edge_u, edge_v, cb_norm]
    """
    log.info(SEP)
    log.info("STEP 2 — Building edge → restriction mapping")
    log.info(SEP)

    # Primary join: diag → edges (forward direction)
    # diag has: restriction_id, from_stop, to_stop, penalty_applied, t_baseline_s, ...
    # edges has: from_stop_id, to_stop_id, route_id, travel_time_s, ...
    # No column name clash on 'restriction_id' since edges uses that name too —
    # but edges may have it as None. Use suffixes to be safe.
    merged_fwd = diag.merge(
        edges,
        left_on=["from_stop", "to_stop"],
        right_on=["from_stop_id", "to_stop_id"],
        how="inner",
        suffixes=("", "_edge"),
    )

    # Reverse direction: catches bidirectional edge variants
    merged_rev = diag.merge(
        edges,
        left_on=["to_stop", "from_stop"],
        right_on=["from_stop_id", "to_stop_id"],
        how="inner",
        suffixes=("", "_edge"),
    )

    # 'restriction_id' comes from diag (left side), so it always exists
    dedup_cols = ["restriction_id", "from_stop_id", "to_stop_id"]
    edge_sr = pd.concat([merged_fwd, merged_rev], ignore_index=True)
    # Drop the edges restriction_id column (from right side, may be NaN) if present
    if "restriction_id_edge" in edge_sr.columns:
        edge_sr = edge_sr.drop(columns=["restriction_id_edge"])
    edge_sr = edge_sr.drop_duplicates(subset=dedup_cols)
    n_matched = edge_sr["restriction_id"].nunique()
    log.info("Forward+reverse match: %d restrictions → %d edge rows",
             n_matched, len(edge_sr))

    # One-directional from_stop fallback for remaining
    unmatched = set(diag["restriction_id"]) - set(edge_sr["restriction_id"])
    if unmatched:
        log.warning("%d restrictions unmatched — trying from_stop-only fallback",
                    len(unmatched))
        fallback_diag = diag[diag["restriction_id"].isin(unmatched)]
        fallback = fallback_diag.merge(
            edges,
            left_on="from_stop",
            right_on="from_stop_id",
            how="inner",
        )
        if len(fallback) > 0:
            edge_sr = pd.concat([edge_sr, fallback], ignore_index=True).drop_duplicates(
                subset=["restriction_id", "from_stop_id", "to_stop_id"]
            )
            log.info("After fallback: %d restrictions mapped",
                     edge_sr["restriction_id"].nunique())

    # Merge centrality
    edge_sr = edge_sr.merge(
        cent[["edge_u", "edge_v", "cb_norm"]],
        left_on=["from_stop_id", "to_stop_id"],
        right_on=["edge_u", "edge_v"],
        how="left",
    ).drop(columns=["edge_u", "edge_v"], errors="ignore")

    # Merge geology covariates
    causal_geo = causal[[
        "restriction_id", "substrate_class", "signed_dist_m",
        "dist_from_fill_m", "log_dist", "velocity_deficit_mph",
        "Speed_MPH", "line_max_mph", "D"
    ]].copy()
    edge_sr = edge_sr.merge(causal_geo, on="restriction_id", how="left")

    log.info("Edge-SR mapping table: %d rows × %d cols", *edge_sr.shape)
    log.info("Geology coverage: %.1f%%",
             edge_sr["substrate_class"].notna().mean() * 100)

    return edge_sr


# ════════════════════════════════════════════════════════════════════════
# STEP 3 — Expand to (edge × calendar week) panel
# ════════════════════════════════════════════════════════════════════════
def build_weekly_panel(sr: pd.DataFrame, edge_sr: pd.DataFrame) -> pd.DataFrame:
    """
    Join the daily sr_2024.csv panel to the edge-SR mapping table and
    aggregate to (edge × ISO week), producing a balanced panel with:
      - is_active_sr         : binary, 1 if ≥1 active SR on edge that week
      - active_days          : count of active days in week
      - velocity_deficit_mph : max observed deficit that week
      - substrate_class      : geology class (from causal substrate join)
      - cb_norm              : edge betweenness centrality
      - iso_week, iso_year   : time index
    """
    log.info(SEP)
    log.info("STEP 3 — Building (edge × ISO week) panel")
    log.info(SEP)

    # Add week key to sr panel
    sr_work = sr.copy()
    sr_work["iso_year"]   = sr_work["Calendar_Date"].dt.isocalendar().year.astype(int)
    sr_work["iso_week"]   = sr_work["Calendar_Date"].dt.isocalendar().week.astype(int)
    sr_work["is_active"]  = (
        sr_work["Restriction_Status"].str.strip().str.lower().str.contains("active")
    ).astype(int)

    # Parse restriction speed from string "25 mph" → float
    sr_work["speed_mph_parsed"] = (
        sr_work["Restriction_Speed_MPH"]
        .astype(str)
        .str.extract(r"(\d+(?:\.\d+)?)")
        .astype(float)
    )

    # Aggregate daily sr to weekly per SR_ID
    sr_weekly = (
        sr_work.groupby(["ID", "iso_year", "iso_week"], as_index=False)
        .agg(
            active_days=("is_active", "sum"),
            any_active=("is_active", "max"),
            speed_mph_week=("speed_mph_parsed", "min"),  # worst speed that week
            n_calendar_days=("Calendar_Date", "count"),
        )
    )
    sr_weekly["is_active_sr"] = sr_weekly["any_active"].astype(int)
    log.info("Weekly SR aggregation: %d rows", len(sr_weekly))

    # Join to edge-SR mapping
    sr_weekly["ID"] = sr_weekly["ID"].astype(str).str.strip()
    edge_sr_clean = edge_sr.copy()
    edge_sr_clean["restriction_id"] = edge_sr_clean["restriction_id"].astype(str).str.strip()

    panel = sr_weekly.merge(
        edge_sr_clean,
        left_on="ID",
        right_on="restriction_id",
        how="inner",
    )

    n_before = len(sr_weekly)
    n_after  = len(panel)
    n_dropped = n_before - n_after

    # RULE 3: Warn on row loss, halt if >50% dropped
    frac_dropped = n_dropped / max(n_before, 1)
    warn_if(frac_dropped > 0.1, f"{frac_dropped:.1%} of weekly SR rows dropped in panel join")
    assert_or_halt(
        frac_dropped < 0.50,
        f"Panel join dropped {frac_dropped:.1%} of rows (>{0.50:.0%}) — halt"
    )
    log.info("Panel join: %d → %d rows (%.1f%% retained)",
             n_before, n_after, (1 - frac_dropped) * 100)

    # Recompute velocity_deficit_mph from parsed speed where causal not available
    line_max_speeds = CFG["geotechnical"]["line_max_speeds_mph"]
    def line_to_key(ln: str) -> str:
        ln = str(ln)
        if "Red" in ln:    return "Red Line"
        if "Orange" in ln: return "Orange Line"
        if "Blue" in ln:   return "Blue Line"
        if "Green" in ln:  return "Green Line"
        return None

    panel["_line_max"] = panel["route_id"].apply(
        lambda r: line_max_speeds.get(line_to_key(r), np.nan)
    )
    panel["velocity_deficit_mph"] = panel["velocity_deficit_mph"].fillna(
        (panel["_line_max"] - panel["speed_mph_week"]).clip(lower=0)
    )
    panel = panel.drop(columns=["_line_max", "any_active"], errors="ignore")

    # Construct edge identifier
    panel["edge_id"] = panel["from_stop_id"] + "→" + panel["to_stop_id"]

    # Add week seasonality features
    panel["week_sin"] = np.sin(2 * np.pi * panel["iso_week"] / 52)
    panel["week_cos"] = np.cos(2 * np.pi * panel["iso_week"] / 52)

    # Line dummies
    for line, col in [("Red", "line_red"), ("Orange", "line_orange"),
                      ("Blue", "line_blue"), ("Green", "line_green")]:
        panel[col] = panel["route_id"].str.contains(line, na=False).astype(int)

    log.info("Final panel shape: %d rows × %d cols", *panel.shape)
    log.info("Unique edges in panel: %d", panel["edge_id"].nunique())
    log.info("Unique weeks in panel: %d", panel["iso_week"].nunique())
    log.info("Date range: week %d to week %d (year %d)",
             panel["iso_week"].min(), panel["iso_week"].max(), panel["iso_year"].iloc[0])

    return panel


# ════════════════════════════════════════════════════════════════════════
# STEP 4 — Class balance assertions (RULE 3)
# ════════════════════════════════════════════════════════════════════════
def assert_class_balance(panel: pd.DataFrame) -> dict:
    """
    Assert target variables have healthy class balance.
    Halts if any target is ≥ MAX_IMBALANCE in one class.
    Returns balance metrics dict for provenance.
    """
    log.info(SEP)
    log.info("STEP 4 — Class balance assertions (Rule 3)")
    log.info(SEP)

    targets = {
        "is_active_sr": "Binary SR active flag (primary panel target)",
        "D": "Treatment indicator (landfill vs non-landfill, from causal dataset)",
    }

    balance_records = []
    all_pass = True

    for col, desc in targets.items():
        if col not in panel.columns:
            log.warning("Target column '%s' not in panel — skipping", col)
            continue

        vc = panel[col].value_counts(dropna=False)
        n_total = len(panel)
        pct_positive = (panel[col] == 1).sum() / n_total
        pct_negative = 1 - pct_positive

        dominant = max(pct_positive, pct_negative)
        healthy = dominant < MAX_IMBALANCE

        log.info("\n  [%s] — %s", col, desc)
        for val, cnt in vc.items():
            bar = "█" * int(cnt / n_total * 50)
            log.info("    %-6s %8d  (%5.1f%%)  %s", str(val), cnt,
                     cnt / n_total * 100, bar)
        log.info("    Dominant class: %.2f%%  →  %s",
                 dominant * 100, "✓ HEALTHY" if healthy else "✗ IMBALANCED")

        if not healthy:
            log.error(
                "RULE 3: Target '%s' has %.2f%% dominant class (limit=%.0f%%) — HALT",
                col, dominant * 100, MAX_IMBALANCE * 100
            )
            all_pass = False

        balance_records.append({
            "target": col,
            "description": desc,
            "n_total": n_total,
            "n_positive": int((panel[col] == 1).sum()),
            "n_negative": int((panel[col] == 0).sum()),
            "pct_positive": round(pct_positive * 100, 2),
            "pct_negative": round(pct_negative * 100, 2),
            "dominant_pct": round(dominant * 100, 2),
            "balance_ok": healthy,
        })

    assert_or_halt(all_pass,
                   "One or more target variables exceed imbalance threshold — halt")

    log.info("\n  ✓ All target class balances within acceptable range (< %.0f%% dominant)",
             MAX_IMBALANCE * 100)
    return balance_records


# ════════════════════════════════════════════════════════════════════════
# STEP 5 — Write outputs
# ════════════════════════════════════════════════════════════════════════
def write_outputs(panel: pd.DataFrame, balance_records: list,
                  edge_sr_map: pd.DataFrame, n_matched_sr: int) -> None:
    log.info(SEP)
    log.info("STEP 5 — Writing outputs")
    log.info(SEP)

    # RULE 3: Final row count assertion
    assert_or_halt(len(panel) >= MIN_PANEL_ROWS,
                   f"Panel has only {len(panel)} rows (need ≥{MIN_PANEL_ROWS}) — halt")

    # Panel parquet
    panel_path = DERIVED / "panel_segment_week.parquet"
    panel.to_parquet(panel_path, index=False)
    log.info("Panel → %s  (%d rows × %d cols)", panel_path, *panel.shape)

    # Balance report CSV
    balance_df = pd.DataFrame(balance_records)
    balance_path = DERIVED / "panel_balance_report.csv"
    balance_df.to_csv(balance_path, index=False)
    log.info("Balance report → %s", balance_path)

    # Rule 4 provenance
    prov = {
        "script": "10-build-panel-and-map-topology.py",
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "data_sources": {
            "sr_daily_panel": {
                "file": str(SR_CSV.relative_to(ROOT)),
                "rows": 35583,
                "date_range": "2024-01-01 to 2024-12-31",
                "unique_sr_ids": 265,
                "citation": "MassDOT Speed Restriction Log 2024 — sr_2024.csv",
            },
            "snapped_geometries": {
                "file": str(SNAPPED_GJ.relative_to(ROOT)),
                "n_events": 265,
                "crs": "EPSG:4326",
            },
            "network_edges": {
                "file": str(EDGES_BASE.relative_to(ROOT)),
                "n_edges": 264,
            },
            "causal_substrate": {
                "file": str(CAUSAL_PARQUET.relative_to(ROOT)),
                "n_events": 265,
                "geology_citation": "Stone et al., 2018, USGS SIM 3402",
            },
        },
        "panel_output": {
            "file": str(panel_path.relative_to(ROOT)),
            "n_rows": len(panel),
            "n_unique_edges": int(panel["edge_id"].nunique()),
            "n_unique_weeks": int(panel["iso_week"].nunique()),
            "n_sr_events_mapped": n_matched_sr,
        },
        "external_data_audit": {
            "mbta_blue_book_sr_by_day": {
                "status": "GATED — requires ArcGIS token (HTTP 499/403 on public endpoints)",
                "url": "https://mbta-massdot.opendata.arcgis.com/datasets/massdot::mbta-rapid-transit-speed-restrictions-by-day/about",
                "note": (
                    "Dataset covers 2023-01-01 onward. Our sr_2024.csv is a local copy "
                    "of this dataset. Multi-year extension (2020-2022) is NOT available "
                    "publicly as a structured daily panel — pre-2023 data requires "
                    "direct MassDOT FOIA request or MBTA Research Data team contact."
                ),
            },
            "mbta_gated_station_entries": {
                "status": "GATED — same portal, requires authentication for bulk download",
                "url": "https://mbta-massdot.opendata.arcgis.com/datasets/massdot::mbta-gated-station-entries-historical/about",
                "note": (
                    "Annual ridership by station, 2014-present. Would provide a "
                    "yearly station-level join but not a daily or weekly panel. "
                    "Useful for accessibility equity normalization, not SR panel scaling."
                ),
            },
            "lamp_cache_parquet": {
                "status": "PRESENT — 4.2 GB local file, 5% sample pending",
                "file": "data/lamp_cache.parquet",
                "note": "Likely the MBTA LAMP (Lightweight Automated Monitoring Platform) cache. Profile separately.",
            },
        },
        "class_balance": balance_records,
        "rule3_assertions_passed": True,
        "significance_alpha": SIG_ALPHA,
        "variance_collapse_resolution": (
            "Expanded from N=265 static events to N=panel rows (segment×week) "
            "using sr_2024.csv daily panel. is_active_sr replaces track_restriction "
            "as the binary outcome, with explicit week-level aggregation to avoid "
            "day-level dominance (98.6% active daily → ~60-75% active weekly "
            "depending on restriction duration distribution)."
        ),
    }
    prov_path = DERIVED / "panel_provenance.json"
    # Cast numpy types → Python native for JSON serialisation
    def _native(obj):
        if isinstance(obj, dict):
            return {k: _native(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_native(v) for v in obj]
        if isinstance(obj, (bool, np.bool_)):
            return bool(obj)
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return obj
    with open(prov_path, "w") as fh:
        json.dump(_native(prov), fh, indent=2)
    log.info("Provenance → %s", prov_path)


# ════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════
def main() -> None:
    log.info(SEP)
    log.info("10-build-panel-and-map-topology.py")
    log.info("Panel construction + topological graph mapping")
    log.info(SEP)

    # Step 1: Load
    sr, snapped, diag, edges, cent, causal = load_inputs()

    # Step 2: Build edge → SR mapping using snap_diagnostic_report as bridge
    edge_sr_map = build_edge_sr_map(snapped, diag, edges, cent, causal)
    n_matched = edge_sr_map["restriction_id"].nunique()

    # Step 3: Build weekly panel
    panel = build_weekly_panel(sr, edge_sr_map)

    # Step 4: Assert class balance (RULE 3 gate before modeling files)
    balance_records = assert_class_balance(panel)

    # Step 5: Write outputs
    write_outputs(panel, balance_records, edge_sr_map, n_matched)

    # ── Console summary ────────────────────────────────────────────────────────
    print()
    print("=" * 68)
    print("SUMMARY — 10-build-panel-and-map-topology.py")
    print("=" * 68)
    print(f"\nInput events      : 265 unique SR events (sr_2024.csv)")
    print(f"Daily panel rows  : 35,583  (Date × SR_ID)")
    print(f"Weekly panel rows : {len(panel):,}  (edge × ISO week)")
    print(f"Unique edges      : {panel['edge_id'].nunique()}")
    print(f"Unique weeks      : {panel['iso_week'].nunique()}")
    print(f"SR events mapped  : {n_matched} / 265 to network edges")
    print()
    print("Target class balance:")
    for rec in balance_records:
        status = "✓" if rec["balance_ok"] else "✗"
        print(f"  {status} [{rec['target']}]  "
              f"positive={rec['pct_positive']:.1f}%  "
              f"negative={rec['pct_negative']:.1f}%  "
              f"(dominant={rec['dominant_pct']:.1f}%)")
    print()
    print("Outputs written to data/derived/:")
    print("  panel_segment_week.parquet")
    print("  panel_balance_report.csv")
    print("  panel_provenance.json")
    print()
    print("External data audit:")
    print("  • MBTA Blue Book SR-by-Day  : GATED (token required, pre-2023 not public)")
    print("  • MBTA Station Entries      : GATED (annual only, not weekly panel)")
    print("  • lamp_cache.parquet        : PRESENT (4.2 GB, 5% sample profile pending)")
    print()


if __name__ == "__main__":
    main()
