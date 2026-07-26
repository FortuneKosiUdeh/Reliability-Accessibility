#!/usr/bin/env python3
"""
07-build-centrality-graph.py
────────────────────────────────────────────────────────────────────────────
Stage 7 (v4.1) — Continuous Velocity-Deficit Weighting + Off-Peak Graph Build
Project : The Geotechnical Time Tax v4.1
Config  : ../config.json  (Rule 5 — ALL parameters managed there)

────────────────────────────────────────────────────────────────────────────
v4.1 Methodological Upgrade: Continuous Physical Δt (replaces binary SR flag)
────────────────────────────────────────────────────────────────────────────

In v4.0, the SR penalty was the raw GTFS-inferred Δt (a number derived from
comparing scheduled trip times with vs. without the restriction). That approach
inherited the GTFS scheduler's rounding and is effectively binary per-trip.

In v4.1, the physical time penalty is computed algebraically from first
principles, using the MassDOT-reported restriction geometry:

  STEP 1 — Infer V_max from baseline physics:
      V_max (mph) = seg_dist_mi / (t_baseline_s / 3600)
      where seg_dist_mi = inter-stop Euclidean distance (EPSG:32619)

  STEP 2 — Extract V_rest directly from MassDOT SR log:
      V_rest (mph) = restriction_speed_mph  [already on edge attr from script 02]

  STEP 3 — Compute Speed Drop Severity (continuous, not binary):
      Severity (mph) = V_max - V_rest

  STEP 4 — Physical traversal time deficit across the restricted length:
      L (miles) = restriction_distance_ft / 5280
      Δt (s) = [L / V_rest - L / V_max] × 3600

  STEP 5 — Topologically weighted penalty via Edge Betweenness Centrality:
      t_v4.1(e) = t_baseline(e) + Δt(e) × C_B_norm(e)

  This ensures:
    - Severe degradation (40 mph → 10 mph) carries ~12× higher Δt than minor
      degradation (40 mph → 38 mph) for the same restriction length
    - Edges on critical trunk corridors (high C_B) carry the full penalty
    - Peripheral branch edges (C_B ≈ 0) receive near-zero penalty
    - No penalty is ever applied to unrestricted edges

  Physical sanity guards (Rule 3):
    - V_max must be > V_rest for a valid restriction (else log and skip)
    - Δt must be ≥ 0 for all restricted edges
    - t_v4.1(e) ≥ t_baseline(e) for every edge in the graph

Rule 3 assertions: halt on C_B normalization failure, no-speedup violation,
    off-peak trip count < 100, V_max ≤ 0 edge count logged.

Rule 4 provenance: V_max derivation method, SR source, edge-level Δt table
    saved to data/derived/edge_velocity_deficits.parquet.

Inputs  : data/derived/network_graph.gpickle         (baseline transit graph)
          data/derived/network_graph_degraded_v2.gpickle (SR-tagged graph)
          data/derived/stops_rapid_transit.geojson    (stop lat/lon for geometry)
          data/derived/cbg_boundaries.geojson         (CBG walk links)
          data/raw/gtfs/gtfs_extracted/               (GTFS off-peak trips)

Outputs : data/derived/edge_centrality.parquet
          data/derived/edge_velocity_deficits.parquet  ← NEW in v4.1
          data/derived/network_graph_degraded_v4.gpickle
          data/derived/network_full_baseline_offpeak.gpickle
          data/derived/network_full_degraded_v4.gpickle
          data/derived/provenance_stage7.json
────────────────────────────────────────────────────────────────────────────
"""

import json
import logging
import os
import pickle
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd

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

DERIVED_DIR  = PROJECT_ROOT / CFG["paths"]["derived_dir"]
GTFS_DIR     = PROJECT_ROOT / CFG["paths"]["raw_gtfs_dir"]
CRS_GEO      = CFG["project"]["crs_geographic"]
CRS_PROJ     = CFG["project"]["crs_projected"]

WALK_SPEED_MS = CFG["network"]["walk_speed_mph"] * 1609.34 / 3600.0   # m/s
WALK_BUFFER_M = CFG["network"]["walk_buffer_m"]
CENTRALITY    = CFG["centrality"]

OFFPEAK_START = CFG["isochrone"]["commute_window_start"]
OFFPEAK_END   = CFG["isochrone"]["commute_window_end"]

def _hms_to_sec(hms: str) -> int:
    h, m, s = hms.split(":")
    return int(h) * 3600 + int(m) * 60 + int(s)

OFFPEAK_START_S = _hms_to_sec(OFFPEAK_START)
OFFPEAK_END_S   = _hms_to_sec(OFFPEAK_END)

GRAPH_BASELINE_PATH = PROJECT_ROOT / CFG["paths"]["graph_baseline_transit"]
GRAPH_DEGRADED_V2   = DERIVED_DIR / "network_graph_degraded_v2.gpickle"
GRAPH_DEGRADED_V4   = PROJECT_ROOT / CFG["paths"]["graph_degraded_v4"]
GRAPH_FULL_BASELINE = PROJECT_ROOT / CFG["paths"]["graph_full_baseline"]
GRAPH_FULL_DEGRADED = PROJECT_ROOT / CFG["paths"]["graph_full_degraded"]
CBG_PATH            = PROJECT_ROOT / CFG["paths"]["cbg_boundaries"]
STOPS_PATH          = DERIVED_DIR / "stops_rapid_transit.geojson"
SR_SNAPPED_PATH     = DERIVED_DIR / "speed_restrictions_snapped.geojson"


# ─── 1. LOAD GRAPHS AND BUILD STOP POSITION LOOKUP ────────────────────────────

def load_graphs_and_stops() -> tuple[nx.DiGraph, nx.DiGraph, dict]:
    """
    Load baseline and SR-tagged transit graphs.
    Build a stop_id → projected geometry lookup for Euclidean segment distance.

    Rule 3:
      - Both graphs must have the same node set
      - Stop position lookup must cover ≥ 80% of restricted edge endpoints
    """
    log.info("=" * 70)
    log.info("Stage 7.1 — Loading transit graphs and stop geometry …")

    assert GRAPH_BASELINE_PATH.exists(), (
        f"FATAL: Baseline graph not found at {GRAPH_BASELINE_PATH}."
    )
    assert GRAPH_DEGRADED_V2.exists(), (
        f"FATAL: Degraded v2 graph not found at {GRAPH_DEGRADED_V2}."
    )

    with open(GRAPH_BASELINE_PATH, "rb") as f:
        G_baseline = pickle.load(f)
    with open(GRAPH_DEGRADED_V2, "rb") as f:
        G_degraded_raw = pickle.load(f)

    log.info(
        "Baseline: %d nodes, %d edges | Degraded_v2: %d nodes, %d edges",
        G_baseline.number_of_nodes(), G_baseline.number_of_edges(),
        G_degraded_raw.number_of_nodes(), G_degraded_raw.number_of_edges(),
    )

    # Rule 3: same topology
    assert set(G_baseline.nodes()) == set(G_degraded_raw.nodes()), (
        "FATAL (Rule 3): Baseline and degraded graphs have different node sets."
    )

    # ── Build stop position lookup (projected for metric distances) ───────────
    stop_pos: dict[str, object] = {}
    if STOPS_PATH.exists():
        stops_gdf = gpd.read_file(STOPS_PATH).to_crs(CRS_PROJ)
        for _, row in stops_gdf.iterrows():
            stop_pos[str(row["stop_id"])] = row.geometry
        log.info("Stop positions loaded: %d stops (EPSG:32619)", len(stop_pos))
    else:
        log.warning(
            "STOPS FILE NOT FOUND at %s — V_max inference will use GTFS distance "
            "attribute fallback. Physical Δt may be degraded.", STOPS_PATH
        )

    # Verify coverage on restricted edges
    restricted_nodes = set()
    for u, v, d in G_degraded_raw.edges(data=True):
        if d.get("speed_restricted"):
            restricted_nodes.add(str(u))
            restricted_nodes.add(str(v))
    covered = sum(1 for n in restricted_nodes if n in stop_pos)
    if restricted_nodes:
        coverage_pct = covered / len(restricted_nodes) * 100
        log.info(
            "Stop position coverage on restricted edge endpoints: "
            "%d / %d (%.0f%%)",
            covered, len(restricted_nodes), coverage_pct
        )
        assert coverage_pct >= 80, (
            f"FATAL (Rule 3): Stop position coverage {coverage_pct:.0f}% < 80%. "
            "Cannot infer V_max for most restricted edges."
        )

    log.info(
        "RULE 4 SOURCE: Transit graphs from script 01 (MBTA GTFS) and 02 "
        "(MassDOT SR 2024). Stop positions from stops_rapid_transit.geojson."
    )
    return G_baseline, G_degraded_raw, stop_pos


# ─── 2. COMPUTE EDGE BETWEENNESS CENTRALITY ───────────────────────────────────

def compute_edge_betweenness(G_baseline: nx.DiGraph) -> tuple[dict, dict, float]:
    """
    Compute edge betweenness centrality C_B(e) on the undirected transit graph.

    C_B(e) = Σ_{s≠t}  σ(s,t|e) / σ(s,t)

    Normalized to [0, 1] by dividing by the global maximum.

    Rule 3:
      - max(C_B_norm) == 1.0 after normalization
      - All scores in [0, 1]
    """
    log.info("=" * 70)
    log.info("Stage 7.2 — Computing Edge Betweenness Centrality (n=%d edges) …",
             G_baseline.number_of_edges())

    G_undirected = G_baseline.to_undirected(reciprocal=False)
    raw_cb = nx.edge_betweenness_centrality(
        G_undirected,
        normalized=False,
        weight="travel_time_s",
    )

    assert raw_cb, "FATAL: Edge betweenness returned empty — check graph structure."

    max_cb = max(raw_cb.values())
    assert max_cb > 0, "FATAL (Rule 3): All C_B values are zero — disconnected graph?"

    cb_norm: dict[tuple, float] = {}
    for (u, v), raw_val in raw_cb.items():
        cb_norm[(u, v)] = raw_val / max_cb
        cb_norm[(v, u)] = raw_val / max_cb

    # Rule 3: normalization check
    assert abs(max(cb_norm.values()) - 1.0) < 1e-9, (
        "FATAL (Rule 3): C_B_norm max != 1.0 after normalization."
    )

    n_trunk = sum(1 for v in cb_norm.values() if v > 0.5)
    log.info(
        "C_B_norm: max=1.0 | mean=%.4f | median=%.4f | trunk edges (C_B>0.5): %d",
        float(np.mean(list(cb_norm.values()))),
        float(np.median(list(cb_norm.values()))),
        n_trunk,
    )

    top5 = sorted(raw_cb.items(), key=lambda x: x[1], reverse=True)[:5]
    log.info("Top-5 betweenness edges (trunk links):")
    for (u, v), cb_val in top5:
        edge_data = G_baseline.get_edge_data(u, v, {})
        log.info(
            "  %-12s→%-12s | route=%-10s | C_B_raw=%.1f | C_B_norm=%.4f",
            u, v, edge_data.get("route_id", "?"), cb_val, cb_val / max_cb
        )

    log.info(
        "RULE 4 SOURCE: C_B via networkx edge_betweenness_centrality "
        "(undirected, weighted by travel_time_s). Max C_B_raw = %.1f.", max_cb
    )
    return cb_norm, raw_cb, max_cb


# ─── 3. CONTINUOUS VELOCITY DEFICIT CALCULATION ───────────────────────────────

def compute_continuous_velocity_deficit(
    G_baseline:    nx.DiGraph,
    G_degraded_v2: nx.DiGraph,
    stop_pos:      dict,
    sr_dist_lookup: dict,
) -> dict[tuple, dict]:
    """
    For every speed-restricted edge, compute the exact physical time penalty
    using the MassDOT-reported restriction geometry and continuous velocity
    values — replacing the binary v4.0 approach.

    ── ALGEBRAIC DERIVATION ──────────────────────────────────────────────────

    Let:
        L         = restriction length (miles) from restriction_distance_ft / 5280
        V_max     = inferred baseline speed (mph) = seg_dist_mi / (t_base_s / 3600)
        V_rest    = mandated restricted speed (mph) from restriction_speed_mph
        Severity  = V_max - V_rest  [continuous drop magnitude, mph]

    Physical traversal times across L at each speed:
        T_restricted  = L / V_rest  [hours]
        T_baseline    = L / V_max   [hours]

    Time delta (seconds):
        Δt(e) = (L / V_rest - L / V_max) × 3600
               = L × (1/V_rest - 1/V_max) × 3600   [seconds]

    This is a continuous, physically-grounded penalty proportional to both
    the severity of the speed drop (1/V_rest - 1/V_max) and the length of
    the restricted zone (L). Severe restrictions (e.g., 40→10 mph) inject
    approximately 12× more delay per foot than minor ones (e.g., 40→38 mph).

    ── EDGE V_max DERIVATION ─────────────────────────────────────────────────

    V_max is inferred from geometry and baseline schedule:
        seg_dist_m   = Euclidean distance between stop u and stop v
                       in EPSG:32619 (metric projection)
        seg_dist_mi  = seg_dist_m / 1609.34
        V_max (mph)  = seg_dist_mi / (t_baseline_s / 3600)

    This is mathematically equivalent to the civil engineering formula
    V = d/t and grounded entirely in GTFS-scheduled baseline travel times
    (no external speed data required).

    ── SANITY GUARDS ─────────────────────────────────────────────────────────

    Rule 3 guards applied per edge:
        (a) V_max > 0: geometry is non-degenerate
        (b) V_max > V_rest: restriction is genuinely speed-limiting
        (c) Δt ≥ 0: no edge gains time from a speed restriction
        (d) Edges where V_max ≤ V_rest are assigned Δt = 0 and logged

    Returns dict: {(u, v) → {
        "delta_t_physical_s": float,   # Δt in seconds (continuous physical)
        "v_max_mph":          float,   # inferred baseline speed
        "v_rest_mph":         float,   # mandated restriction speed
        "severity_mph":       float,   # V_max - V_rest (continuous)
        "restriction_length_mi": float,# L in miles (from SR data)
        "seg_dist_mi":        float,   # full inter-stop segment distance
        "restriction_id":     str,
    }}
    """
    log.info("=" * 70)
    log.info("Stage 7.3 — Computing continuous physical velocity deficits …")

    deficit_map: dict[tuple, dict] = {}

    # Counters for diagnostic logging
    n_restricted    = 0
    n_valid         = 0
    n_vmax_zero     = 0   # geometry unavailable
    n_vrest_geq_vmax = 0  # V_rest ≥ V_max (no meaningful restriction)
    n_vrest_zero    = 0   # V_rest = 0 (missing data)

    total_dt_physical  = 0.0
    total_dt_old       = 0.0

    for u, v, d in G_degraded_v2.edges(data=True):
        if not d.get("speed_restricted"):
            continue

        n_restricted += 1
        rid       = str(d.get("restriction_id", ""))
        v_rest    = d.get("restriction_speed_mph")   # mph from MassDOT SR
        t_base_s  = float(G_baseline.get_edge_data(u, v, {}).get(
            "travel_time_s", d.get("travel_time_s", 0)
        ))
        dt_old    = max(0.0, float(d.get("travel_time_s_degraded", t_base_s)) - t_base_s)
        total_dt_old += dt_old

        # ── Restriction length from SR file lookup (Rule 4 sourced) ─────────
        # restriction_distance_ft is NOT stored on graph edges;
        # retrieve it from the snapped SR GeoJSON via restriction_id.
        dist_ft = float(sr_dist_lookup.get(str(rid), 0))
        if dist_ft <= 0:
            log.debug(
                "Edge (%s→%s) rid=%s: restriction_distance_ft not found in SR file "
                "— using 100ft default.", u, v, rid
            )
            dist_ft = 100.0
        L_miles = dist_ft / 5280.0

        # ── Infer V_max from stop geometry + baseline travel time ─────────────
        pu = stop_pos.get(str(u))
        pv = stop_pos.get(str(v))

        if pu is not None and pv is not None:
            seg_dist_m  = pu.distance(pv)            # metres (EPSG:32619)
            seg_dist_mi = seg_dist_m / 1609.34       # miles
        else:
            # Fallback: estimate from restriction length (lower bound)
            seg_dist_mi = L_miles
            n_vmax_zero += 1
            log.debug("Edge (%s→%s): stop positions unavailable — using L as seg_dist.", u, v)

        if t_base_s > 0 and seg_dist_mi > 0:
            v_max_mph = seg_dist_mi / (t_base_s / 3600.0)   # mph
        else:
            v_max_mph = 0.0
            n_vmax_zero += 1

        # ── Guard: V_rest must be positive ────────────────────────────────────
        if not v_rest or v_rest <= 0:
            n_vrest_zero += 1
            log.debug("Edge (%s→%s) rid=%s: V_rest=%.1f — Δt set to 0.", u, v, rid, v_rest or 0)
            deficit_map[(u, v)] = {
                "delta_t_physical_s":    0.0,
                "v_max_mph":             v_max_mph,
                "v_rest_mph":            float(v_rest or 0),
                "severity_mph":          0.0,
                "restriction_length_mi": L_miles,
                "seg_dist_mi":           seg_dist_mi,
                "restriction_id":        rid,
                "note":                  "V_rest_zero",
            }
            continue

        v_rest = float(v_rest)
        severity_mph = v_max_mph - v_rest

        # ── Guard: V_max must exceed V_rest for a valid restriction ───────────
        if v_max_mph <= 0 or v_max_mph <= v_rest:
            # Restriction speed ≥ baseline speed — no meaningful penalty
            n_vrest_geq_vmax += 1
            note = "vmax_leq_vrest" if v_max_mph > 0 else "vmax_zero"
            log.debug(
                "Edge (%s→%s) rid=%s: V_max=%.1f ≤ V_rest=%.1f — Δt=0 (%s).",
                u, v, rid, v_max_mph, v_rest, note
            )
            deficit_map[(u, v)] = {
                "delta_t_physical_s":    0.0,
                "v_max_mph":             v_max_mph,
                "v_rest_mph":            v_rest,
                "severity_mph":          max(0.0, severity_mph),
                "restriction_length_mi": L_miles,
                "seg_dist_mi":           seg_dist_mi,
                "restriction_id":        rid,
                "note":                  note,
            }
            continue

        # ── Physical Δt (seconds) ─────────────────────────────────────────────
        # Δt = L × (1/V_rest - 1/V_max) × 3600
        #
        # Units check:
        #   L [miles] × (1/V_rest [1/mph] - 1/V_max [1/mph]) × 3600 [s/h]
        #   = miles × hours/miles × 3600 s/h
        #   = 3600 × hours = seconds  ✓
        dt_physical = L_miles * (1.0 / v_rest - 1.0 / v_max_mph) * 3600.0

        # Rule 3: Δt must be non-negative
        assert dt_physical >= -1e-6, (
            f"FATAL (Rule 3): Negative physical Δt={dt_physical:.4f}s "
            f"for edge ({u}→{v}) rid={rid}. V_max={v_max_mph:.1f}, "
            f"V_rest={v_rest:.1f}, L={L_miles:.4f}mi. "
            "Check formula and guard conditions."
        )
        dt_physical = max(0.0, dt_physical)
        total_dt_physical += dt_physical
        n_valid += 1

        deficit_map[(u, v)] = {
            "delta_t_physical_s":    round(dt_physical, 4),
            "v_max_mph":             round(v_max_mph,   2),
            "v_rest_mph":            round(v_rest,      2),
            "severity_mph":          round(severity_mph, 2),
            "restriction_length_mi": round(L_miles,     6),
            "seg_dist_mi":           round(seg_dist_mi, 6),
            "restriction_id":        rid,
            "note":                  "ok",
        }

    # ── Summary diagnostics (Rule 4) ──────────────────────────────────────────
    log.info(
        "Velocity deficits computed: %d restricted edges | "
        "%d valid Δt | %d V_max_zero | %d V_rest≥V_max",
        n_restricted, n_valid, n_vmax_zero, n_vrest_geq_vmax
    )
    log.info(
        "Δt comparison: physical total=%.1f s (%.1f min) vs. "
        "old binary total=%.1f s (%.1f min) | ratio=%.2f×",
        total_dt_physical, total_dt_physical / 60,
        total_dt_old,      total_dt_old / 60,
        (total_dt_physical / total_dt_old) if total_dt_old > 0 else 0,
    )

    if n_valid > 0:
        valid_dts = [v["delta_t_physical_s"] for v in deficit_map.values()
                     if v.get("note") == "ok"]
        log.info(
            "Physical Δt stats (valid only): "
            "min=%.1fs | mean=%.1fs | max=%.1fs | median=%.1fs",
            float(np.min(valid_dts)),
            float(np.mean(valid_dts)),
            float(np.max(valid_dts)),
            float(np.median(valid_dts)),
        )

    log.info(
        "RULE 4 SOURCE: V_rest from MassDOT SR 2024 (restriction_speed_mph). "
        "V_max inferred from MBTA GTFS baseline schedule + TIGER stop geometry "
        "(EPSG:32619 Euclidean distance). "
        "L from restriction_distance_ft in snapped SR GeoJSON. "
        "Formula: Δt = L × (1/V_rest - 1/V_max) × 3600 seconds."
    )
    return deficit_map


# ─── 4. APPLY CENTRALITY × CONTINUOUS DEFICIT TO DEGRADED GRAPH ──────────────

def build_v41_degraded_graph(
    G_baseline:  nx.DiGraph,
    cb_norm:     dict,
    deficit_map: dict,
) -> nx.DiGraph:
    """
    Build the v4.1 degraded transit graph by applying:

        t_v4.1(e) = t_baseline(e) + Δt_physical(e) × C_B_norm(e)

    where:
        Δt_physical(e) = continuous physical time penalty from Section 3
        C_B_norm(e)    = globally normalized edge betweenness [0, 1]

    For unrestricted edges: Δt_physical = 0 → t_v4.1 = t_baseline (unchanged).
    For restricted trunk edges (high C_B, high severity): full physical penalty.
    For restricted peripheral edges (low C_B): near-zero penalty.

    Rule 3:
        - Assert t_v4.1(e) ≥ t_baseline(e) for ALL edges (no speedup)
        - Log total penalty distribution across SR severity quartiles
    """
    log.info("=" * 70)
    log.info("Stage 7.4 — Applying continuous velocity-deficit × centrality penalties …")

    G_v41 = G_baseline.copy()
    n_restricted = 0
    n_penalized  = 0
    total_delay  = 0.0
    severity_buckets = {"0-5mph": 0, "5-15mph": 0, "15-25mph": 0, "25+mph": 0}

    for u, v, data in G_baseline.edges(data=True):
        t_base = float(data.get("travel_time_s", 0.0))
        cb_w   = cb_norm.get((u, v), 0.0)
        deficit = deficit_map.get((u, v))

        if deficit is not None and deficit.get("note") == "ok":
            dt_phys = deficit["delta_t_physical_s"]
            sev     = deficit.get("severity_mph", 0)
            n_restricted += 1

            t_v41   = t_base + dt_phys * cb_w
            total_delay += dt_phys * cb_w

            if cb_w > 0 and dt_phys > 0:
                n_penalized += 1

            # Categorize severity for logging
            if   sev < 5:   severity_buckets["0-5mph"]   += 1
            elif sev < 15:  severity_buckets["5-15mph"]  += 1
            elif sev < 25:  severity_buckets["15-25mph"] += 1
            else:           severity_buckets["25+mph"]   += 1

        else:
            t_v41   = t_base
            dt_phys = 0.0
            sev     = 0.0

        # Rule 3: no speedup assertion
        assert t_v41 >= t_base - 1e-6, (
            f"FATAL (Rule 3): Edge ({u}→{v}) has t_v4.1={t_v41:.4f}s "
            f"< t_base={t_base:.4f}s. Speed restriction must not reduce travel time."
        )

        # Write all attributes to v4.1 graph
        G_v41[u][v].update({
            "travel_time_s":           max(t_base, t_v41),   # final routing weight
            "travel_time_s_baseline":  t_base,
            "delta_t_physical_s":      dt_phys,
            "delta_t_v41":             max(0.0, t_v41 - t_base),
            "cb_norm":                 cb_w,
            "v_max_mph":               deficit["v_max_mph"]             if deficit else None,
            "v_rest_mph":              deficit["v_rest_mph"]            if deficit else None,
            "severity_mph":            sev,
            "restriction_length_mi":   deficit["restriction_length_mi"] if deficit else None,
            "restriction_id":          deficit["restriction_id"]        if deficit else None,
            "speed_restricted":        deficit is not None and deficit.get("note") == "ok",
        })

    log.info(
        "v4.1 graph built: %d SR edges | %d with net penalty | "
        "Total added delay = %.1f s (%.1f min)",
        n_restricted, n_penalized, total_delay, total_delay / 60.0,
    )
    log.info("Severity distribution: %s", severity_buckets)
    log.info(
        "RULE 4 SOURCE: t_v4.1(e) = t_baseline(e) + Δt_physical(e) × C_B_norm(e). "
        "MassDOT SR 2024 → V_rest. MBTA GTFS + stop geometry → V_max. "
        "Penalty is continuous and proportional to speed drop severity and "
        "topological criticality."
    )
    return G_v41


# ─── 5. SAVE EDGE TABLES ──────────────────────────────────────────────────────

def save_edge_tables(
    G_baseline:  nx.DiGraph,
    deficit_map: dict,
    raw_cb:      dict,
    max_cb:      float,
) -> None:
    """Export edge-level centrality and velocity deficit tables. Rule 1: → derived/."""

    # ── Betweenness centrality table ──────────────────────────────────────────
    cb_rows = []
    for u, v, data in G_baseline.edges(data=True):
        cb_raw = raw_cb.get((u, v), raw_cb.get((v, u), 0.0))
        cb_n   = cb_raw / max_cb if max_cb > 0 else 0.0
        cb_rows.append({
            "edge_u":           u,
            "edge_v":           v,
            "route_id":         data.get("route_id", ""),
            "travel_time_s":    data.get("travel_time_s", 0.0),
            "cb_raw":           round(cb_raw, 4),
            "cb_norm":          round(cb_n,   6),
        })
    pd.DataFrame(cb_rows).to_parquet(DERIVED_DIR / "edge_centrality.parquet", index=False)

    # ── Velocity deficit table (v4.1 new output) ──────────────────────────────
    vd_rows = []
    for (u, v), deficit in deficit_map.items():
        vd_rows.append({
            "edge_u":                u,
            "edge_v":                v,
            "restriction_id":        deficit.get("restriction_id", ""),
            "v_max_mph":             deficit.get("v_max_mph", 0),
            "v_rest_mph":            deficit.get("v_rest_mph", 0),
            "severity_mph":          deficit.get("severity_mph", 0),
            "restriction_length_mi": deficit.get("restriction_length_mi", 0),
            "seg_dist_mi":           deficit.get("seg_dist_mi", 0),
            "delta_t_physical_s":    deficit.get("delta_t_physical_s", 0),
            "note":                  deficit.get("note", ""),
        })
    pd.DataFrame(vd_rows).to_parquet(
        DERIVED_DIR / "edge_velocity_deficits.parquet", index=False
    )
    log.info(
        "Edge tables saved: edge_centrality.parquet (%d rows) | "
        "edge_velocity_deficits.parquet (%d rows)",
        len(cb_rows), len(vd_rows)
    )


# ─── 6. BUILD OFF-PEAK MULTIMODAL GRAPHS ──────────────────────────────────────

def build_offpeak_multimodal_graphs(
    G_transit_baseline: nx.DiGraph,
    G_transit_v41:      nx.DiGraph,
) -> tuple[nx.DiGraph, nx.DiGraph]:
    """
    Reconstruct full multimodal (transit + walk) graphs for the off-peak window.
    Off-peak: 22:00–23:59 (from config.json).

    Steps:
      1. Load GTFS stop_times; filter to off-peak RT trips
      2. Compute average off-peak scheduled travel time per stop pair
      3. Update both graphs with off-peak edge weights
      4. Add CBG → stop walk links (≤ 800 m walk buffer)

    Rule 3:
      - Off-peak trip count ≥ 100
    """
    log.info("=" * 70)
    log.info(
        "Stage 7.5 — Building off-peak multimodal graphs (%s–%s) …",
        OFFPEAK_START, OFFPEAK_END
    )

    # ── GTFS stop_times filter ────────────────────────────────────────────────
    stop_times = pd.read_csv(
        GTFS_DIR / "stop_times.txt",
        usecols=["trip_id", "stop_id", "stop_sequence", "departure_time"],
        dtype=str,
    )
    trips_meta = pd.read_csv(GTFS_DIR / "trips.txt",  usecols=["trip_id","route_id"], dtype=str)
    routes     = pd.read_csv(GTFS_DIR / "routes.txt", usecols=["route_id","route_type"], dtype=str)

    rt_types   = [str(x) for x in CFG["network"]["rapid_transit_route_types"]]
    rt_lines   = set(CFG["network"]["rapid_transit_line_ids"])
    rt_route_ids = routes[routes["route_type"].isin(rt_types)]["route_id"].tolist()
    rt_route_ids = [r for r in rt_route_ids if any(l in r for l in rt_lines)]
    rt_trips   = trips_meta[trips_meta["route_id"].isin(rt_route_ids)]["trip_id"].unique()

    def hms_to_sec(t: str) -> int:
        try:
            p = t.strip().split(":")
            return int(p[0])*3600 + int(p[1])*60 + int(p[2])
        except Exception:
            return -1

    st_rt = stop_times[stop_times["trip_id"].isin(rt_trips)].copy()
    st_rt["dep_s"] = st_rt["departure_time"].map(hms_to_sec)
    st_op = st_rt[(st_rt["dep_s"] >= OFFPEAK_START_S) & (st_rt["dep_s"] <= OFFPEAK_END_S)].copy()
    n_trips = st_op["trip_id"].nunique()

    log.info(
        "Off-peak stop_times: %d records | %d unique RT trips (%s–%s)",
        len(st_op), n_trips, OFFPEAK_START, OFFPEAK_END
    )

    # Rule 3
    assert n_trips >= 100, (
        f"FATAL (Rule 3): Only {n_trips} off-peak trips. "
        "Minimum 100 required. Check GTFS coverage."
    )
    log.info(
        "RULE 4 SOURCE: MBTA GTFS stop_times filtered to off-peak "
        "%s–%s. %d trips active.", OFFPEAK_START, OFFPEAK_END, n_trips
    )

    # ── Average off-peak edge travel times ────────────────────────────────────
    st_op = st_op.sort_values(["trip_id","stop_sequence"])
    st_op["stop_sequence"] = pd.to_numeric(st_op["stop_sequence"], errors="coerce")
    st_op["next_stop"]  = st_op.groupby("trip_id")["stop_id"].shift(-1)
    st_op["next_dep_s"] = st_op.groupby("trip_id")["dep_s"].shift(-1)
    pairs = st_op.dropna(subset=["next_stop","next_dep_s"]).copy()
    pairs["edge_time_s"] = pairs["next_dep_s"] - pairs["dep_s"]
    pairs = pairs[pairs["edge_time_s"] > 0]
    edge_times = (
        pairs.groupby(["stop_id","next_stop"])["edge_time_s"]
        .mean().reset_index()
    )
    edge_times.columns = ["u","v","travel_time_s"]
    log.info("Off-peak transit edges: %d unique stop pairs | %d updated", len(edge_times),
             edge_times[edge_times["u"].isin(set(G_transit_baseline.nodes()))].shape[0])

    # ── Apply off-peak times to both graphs ───────────────────────────────────
    G_op_base = G_transit_baseline.copy()
    G_op_v41  = G_transit_v41.copy()

    for _, row in edge_times.iterrows():
        u, v, t_op = row["u"], row["v"], float(row["travel_time_s"])
        if G_op_base.has_edge(u, v):
            G_op_base[u][v]["travel_time_s"] = t_op
        if G_op_v41.has_edge(u, v):
            # v4.1: off-peak baseline + continuous velocity penalty
            dt_v41 = G_op_v41[u][v].get("delta_t_v41", 0.0)
            G_op_v41[u][v]["travel_time_s"] = t_op + dt_v41

    # ── Walk access/egress links from CBG centroids ───────────────────────────
    if CBG_PATH.exists():
        cbg_gdf  = gpd.read_file(CBG_PATH).to_crs(CRS_GEO)
        cbg_proj = cbg_gdf.to_crs(CRS_PROJ)

        if "cbg_geoid" not in cbg_gdf.columns:
            cbg_gdf["cbg_geoid"] = cbg_gdf["GEOID"].astype(str).str.zfill(12) \
                if "GEOID" in cbg_gdf.columns else cbg_gdf.index.astype(str)

        if STOPS_PATH.exists():
            stops_gdf = gpd.read_file(STOPS_PATH).to_crs(CRS_PROJ)
            stop_pts  = {
                row["stop_id"]: row.geometry
                for _, row in stops_gdf.iterrows()
                if row["stop_id"] in G_op_base.nodes()
            }
        else:
            stop_pts = {}
            log.warning("stops_rapid_transit.geojson not found — walk links skipped.")

        walk_added = 0
        for _, cbg_row in cbg_gdf.iterrows():
            zone_id      = str(cbg_row.get("cbg_geoid", cbg_row.name))
            centroid_proj = cbg_proj.loc[cbg_row.name].geometry.centroid

            for stop_id, stop_pt in stop_pts.items():
                dist_m = centroid_proj.distance(stop_pt)
                if dist_m <= WALK_BUFFER_M:
                    walk_time_s = dist_m / WALK_SPEED_MS
                    for G in [G_op_base, G_op_v41]:
                        G.add_edge(zone_id, stop_id, travel_time_s=walk_time_s, edge_type="walk")
                        G.add_edge(stop_id, zone_id, travel_time_s=walk_time_s, edge_type="walk")
                    walk_added += 1

        log.info(
            "Walk links added: %d directed edges | %d CBG centroids | buffer=%dm",
            walk_added, len(cbg_gdf), WALK_BUFFER_M
        )
    else:
        log.warning("CBG boundaries not found — walk links skipped. Run script 06 first.")
        # Fallback: copy walk links from existing full baseline graph
        full_base_path = DERIVED_DIR / "network_full_baseline.gpickle"
        if full_base_path.exists():
            with open(full_base_path, "rb") as f:
                G_old = pickle.load(f)
            walk_edges = [(u, v, d) for u, v, d in G_old.edges(data=True)
                          if d.get("edge_type") == "walk"]
            G_op_base.add_edges_from(walk_edges)
            G_op_v41.add_edges_from(walk_edges)
            log.info("Fallback: copied %d walk edges from existing full baseline.", len(walk_edges))

    return G_op_base, G_op_v41


# ─── 7. EXPORT ALL GRAPH ARTIFACTS ────────────────────────────────────────────

def export_graphs(
    G_transit_v41:   nx.DiGraph,
    G_full_baseline: nx.DiGraph,
    G_full_v41:      nx.DiGraph,
    deficit_map:     dict,
    raw_cb:          dict,
    max_cb:          float,
) -> None:
    """Export all graph artifacts to data/derived/. Rule 1: never touch raw/."""
    log.info("=" * 70)
    log.info("Stage 7.6 — Exporting graph artifacts …")

    for path, graph, label in [
        (GRAPH_DEGRADED_V4,   G_transit_v41,   "transit degraded v4.1"),
        (GRAPH_FULL_BASELINE, G_full_baseline,  "full baseline off-peak"),
        (GRAPH_FULL_DEGRADED, G_full_v41,       "full degraded v4.1 off-peak"),
    ]:
        with open(path, "wb") as f:
            pickle.dump(graph, f, protocol=pickle.HIGHEST_PROTOCOL)
        log.info(
            "Saved %-30s: %d nodes, %d edges → %s",
            label, graph.number_of_nodes(), graph.number_of_edges(), path
        )

    # ── Velocity deficit summary statistics ───────────────────────────────────
    valid_deficits = [d for d in deficit_map.values() if d.get("note") == "ok"]
    n_valid = len(valid_deficits)

    prov = {
        "script":           "07-build-centrality-graph.py",
        "version":          "4.1.0",
        "run_timestamp":    pd.Timestamp.utcnow().isoformat(),
        "config_version":   CFG["project"]["version"],
        "methodology":      "continuous_velocity_deficit",
        "penalty_formula":  "t_v4.1(e) = t_baseline(e) + L*(1/V_rest - 1/V_max)*3600 * C_B_norm(e)",
        "centrality_method": CENTRALITY["method"],
        "normalization":    CENTRALITY["normalization"],
        "max_cb_raw":       float(max_cb),
        "offpeak_window":   f"{OFFPEAK_START}–{OFFPEAK_END}",
        "n_restricted_edges": len(deficit_map),
        "n_valid_deficits":   n_valid,
        "velocity_deficit_stats": {
            "mean_delta_t_s":   round(float(np.mean([d["delta_t_physical_s"] for d in valid_deficits])), 2) if n_valid else 0,
            "max_delta_t_s":    round(float(np.max( [d["delta_t_physical_s"] for d in valid_deficits])), 2) if n_valid else 0,
            "mean_severity_mph": round(float(np.mean([d["severity_mph"] for d in valid_deficits])), 2) if n_valid else 0,
            "max_severity_mph": round(float(np.max( [d["severity_mph"] for d in valid_deficits])), 2) if n_valid else 0,
        },
        "graph_full_baseline_nodes": G_full_baseline.number_of_nodes(),
        "graph_full_degraded_nodes": G_full_v41.number_of_nodes(),
        "graph_full_degraded_edges": G_full_v41.number_of_edges(),
        "data_sources": {
            "v_rest":    "MassDOT Speed Restriction Log 2024 (restriction_speed_mph)",
            "v_max":     "MBTA GTFS baseline schedule + TIGER 2022 stop geometry (EPSG:32619)",
            "length":    "MassDOT SR restriction_distance_ft",
            "centrality": "networkx edge_betweenness_centrality (undirected, weighted)",
            "offpeak":   f"MBTA GTFS stop_times {OFFPEAK_START}–{OFFPEAK_END}",
        },
    }
    with open(DERIVED_DIR / "provenance_stage7.json", "w") as f:
        json.dump(prov, f, indent=2)
    log.info("Provenance written: data/derived/provenance_stage7.json")


# ─── 8. MAIN ──────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("=" * 70)
    log.info(
        "STAGE 7 (v4.1) — Continuous Velocity-Deficit Graph "
        "(07-build-centrality-graph.py)"
    )
    log.info("=" * 70)
    log.info(
        "Methodology: Δt = L × (1/V_rest - 1/V_max) × 3600 × C_B_norm | "
        "Off-peak: %s–%s", OFFPEAK_START, OFFPEAK_END
    )

    # ── 7.1: Load graphs + stop positions ────────────────────────────────────
    G_baseline, G_degraded_raw, stop_pos = load_graphs_and_stops()

    # ── Load SR distance lookup (restriction_id → restriction_distance_ft) ───
    log.info("Loading SR distance lookup from %s …", SR_SNAPPED_PATH)
    assert SR_SNAPPED_PATH.exists(), (
        f"FATAL: Speed restrictions snapped file not found at {SR_SNAPPED_PATH}. "
        "Run src/02-snag-restrictions.py first."
    )
    sr_gdf = gpd.read_file(SR_SNAPPED_PATH)
    sr_dist_lookup = sr_gdf.set_index("restriction_id")["restriction_distance_ft"].to_dict()
    n_matched_preview = sum(
        1 for _, _, d in G_degraded_raw.edges(data=True)
        if d.get("speed_restricted") and str(d.get("restriction_id", "")) in sr_dist_lookup
    )
    n_restricted_total = sum(
        1 for _, _, d in G_degraded_raw.edges(data=True) if d.get("speed_restricted")
    )
    log.info(
        "SR lookup: %d entries | matched %d / %d restricted graph edges (%.0f%%)",
        len(sr_dist_lookup), n_matched_preview, n_restricted_total,
        n_matched_preview / max(n_restricted_total, 1) * 100
    )
    log.info(
        "RULE 4 SOURCE: restriction_distance_ft from %s.", SR_SNAPPED_PATH
    )

    # ── 7.2: Edge betweenness centrality ─────────────────────────────────────
    cb_norm, raw_cb, max_cb = compute_edge_betweenness(G_baseline)

    # ── 7.3: Continuous velocity deficit per edge ─────────────────────────────
    deficit_map = compute_continuous_velocity_deficit(
        G_baseline, G_degraded_raw, stop_pos, sr_dist_lookup
    )

    # ── 7.4: Apply centrality × continuous deficit ────────────────────────────
    G_transit_v41 = build_v41_degraded_graph(G_baseline, cb_norm, deficit_map)

    # ── 7.5: Off-peak multimodal graphs ──────────────────────────────────────
    G_full_baseline, G_full_v41 = build_offpeak_multimodal_graphs(G_baseline, G_transit_v41)

    # ── 7.6: Save edge tables ─────────────────────────────────────────────────
    save_edge_tables(G_baseline, deficit_map, raw_cb, max_cb)

    # ── 7.7: Export all graphs ────────────────────────────────────────────────
    export_graphs(G_transit_v41, G_full_baseline, G_full_v41, deficit_map, raw_cb, max_cb)

    log.info("=" * 70)
    log.info("Stage 7 (v4.1) complete. Proceed to:")
    log.info("  python src/08-compute-isochrones-cbg.py")
    log.info("  python src/09-run-advanced-regression.py")
    log.info("=" * 70)


if __name__ == "__main__":
    main()
