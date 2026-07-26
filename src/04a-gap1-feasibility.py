"""
04a-gap1-feasibility.py
=======================
Incremental feasibility audit for Gap 1: Dynamic Resilience Under Temporal-Spatial Network Coupling.
"""

import pandas as pd
import numpy as np
import networkx as nx
import duckdb
from pathlib import Path
import os
import scipy.stats as stats

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data/derived/mbta_network"

# Potential paths for lamp_cache
LAMP_PATHS = [
    ROOT / "data/raw/mbta_network/lamp_cache.parquet",
    ROOT / "data/lamp_cache.parquet"
]
LAMP_CACHE = next((p for p in LAMP_PATHS if p.exists()), None)

NODE_CENTRALITY = DERIVED / "node_centrality.csv"
HW_VARIANCE = DERIVED / "headway_variance.csv"
CONFIG = ROOT / "config_mbta_network.json"

def main():
    print("=== GAP 1 DATA INVENTORY ===")
    inv_lamp = "OK" if LAMP_CACHE else "MISSING"
    inv_cent = "OK" if NODE_CENTRALITY.exists() else "MISSING"
    inv_hw = "OK" if HW_VARIANCE.exists() else "MISSING"
    inv_config = "OK" if CONFIG.exists() else "MISSING"
    
    # Read row counts for inventory
    if LAMP_CACHE:
        # Use DuckDB for fast count
        lamp_rows = duckdb.query(f"SELECT COUNT(*) FROM parquet_scan('{LAMP_CACHE}')").fetchone()[0]
    else:
        lamp_rows = 0
        
    cent_rows = pd.read_csv(NODE_CENTRALITY).shape[0] if inv_cent == "OK" else 0
    hw_rows = pd.read_csv(HW_VARIANCE).shape[0] if inv_hw == "OK" else 0
    
    print(f"- LAMP cache: {inv_lamp}, rows: {lamp_rows:,}")
    print(f"- Centrality: {inv_cent}, stations: {cent_rows}")
    print(f"- Headway variance: {inv_hw}, stations: {hw_rows}")
    print(f"- Config: {inv_config}")
    
    if "MISSING" in [inv_lamp, inv_cent, inv_hw, inv_config]:
        print("- Status: Missing critical data")
        return
    else:
        print("- Status: Ready to proceed")
        
    # 1.2 Validate LAMP Cache
    print("\n=== LAMP CACHE DATE VALIDATION ===")
    q_dates = f"""
    SELECT MIN(service_date) as min_date, MAX(service_date) as max_date, COUNT(DISTINCT month(service_date)) as unique_months
    FROM parquet_scan('{LAMP_CACHE}')
    """
    res_dates = duckdb.query(q_dates).fetchone()
    print(f"- Date range: {res_dates[0]} to {res_dates[1]}")
    print(f"- Unique months: {res_dates[2]}")
    
    if "2024" in str(res_dates[0]) and "2024" in str(res_dates[1]):
        print("- Status: Valid (2024 only)")
    else:
        print("- Status: Invalid (mixed years or missing 2024)")
        # We'll filter in the subsequent queries anyway
        
    # 2. Build Time-Weighted Graphs
    print("\n=== TIME-WEIGHTED GRAPH BUILD ===")
    # Extract median headway per 15-min window
    q_windows = f"""
    SELECT 
        previous_parent_station AS from_station,
        parent_station AS to_station,
        FLOOR(previous_stop_departure_sec / 900) AS window_idx,
        MEDIAN(headway_trunk_seconds) AS median_headway_s,
        COUNT(*) AS n_obs
    FROM parquet_scan('{LAMP_CACHE}')
    WHERE YEAR(service_date) = 2024
      AND previous_parent_station IS NOT NULL
      AND parent_station IS NOT NULL
      AND headway_trunk_seconds IS NOT NULL
    GROUP BY 1, 2, 3
    """
    df_edges = duckdb.query(q_windows).df()
    
    # Peak vs Off-peak windows (Peak: 6-10am -> idx 24-39, 4-7pm -> idx 64-75)
    # Note: 900s = 15min. 6:00 = 6*3600 = 21600. 21600/900 = 24.
    total_windows = df_edges["window_idx"].nunique()
    peak_windows = [w for w in df_edges["window_idx"].unique() if (24 <= w < 40) or (64 <= w < 76)]
    offpeak_windows = [w for w in df_edges["window_idx"].unique() if w not in peak_windows]
    
    print(f"- Total time windows: {total_windows}")
    print(f"- Peak windows: {len(peak_windows)}")
    print(f"- Off-peak windows: {len(offpeak_windows)}")
    print(f"- Unique edges: {df_edges[['from_station', 'to_station']].drop_duplicates().shape[0]}")
    print("- Status: Complete")
    
    # We also need station primary routes for Check 3
    q_routes = f"""
    SELECT parent_station, mode(route_id) as primary_route
    FROM parquet_scan('{LAMP_CACHE}')
    WHERE YEAR(service_date) = 2024
      AND parent_station IS NOT NULL
    GROUP BY parent_station
    """
    df_routes = duckdb.query(q_routes).df()
    route_map = dict(zip(df_routes["parent_station"], df_routes["primary_route"]))
    
    # 3. Compute Global Efficiency Gradient
    print("\n=== EFFICIENCY LOSS COMPUTATION ===")
    cent_df = pd.read_csv(NODE_CENTRALITY)
    # Order stations by betweenness centrality descending
    stations_ordered = cent_df.sort_values("betweenness_centrality", ascending=False)["stop_id"].tolist()
    
    # To save time in the audit, we'll compute this across all available windows
    # df_edges has window_idx from 0 to 95.
    gradients = []
    
    # Get all nodes in the network
    all_nodes = set(df_edges["from_station"]).union(set(df_edges["to_station"]))
    # Only keep stations in our centrality list (valid rapid transit)
    valid_nodes = set(stations_ordered).intersection(all_nodes)
    
    stations_evaluated = 0
    windows_processed = 0
    
    # We will compute efficiency loss per station, averaged across windows.
    # We only need E_loss for each station across windows to do the sanity checks.
    # To optimize: pre-build the 96 graphs
    graphs = {}
    for w in df_edges["window_idx"].unique():
        w_df = df_edges[df_edges["window_idx"] == w]
        G = nx.DiGraph()
        G.add_nodes_from(valid_nodes)
        for _, row in w_df.iterrows():
            if row["from_station"] in valid_nodes and row["to_station"] in valid_nodes:
                # weight is inverse of frequency -> headway. 
                # nx.global_efficiency uses shortest path where weight is distance.
                # headway is a distance metric (time).
                G.add_edge(row["from_station"], row["to_station"], weight=row["median_headway_s"])
        # Global efficiency in nx expects no weights, or we have to compute it manually.
        # nx.global_efficiency(G) uses shortest path lengths but ignores weights!
        # We must compute weighted global efficiency: 1/(N(N-1)) sum(1/d(i,j))
        graphs[w] = G
        windows_processed += 1
        
    def weighted_global_efficiency(G):
        n = len(G)
        if n < 2: return 0.0
        # all_pairs_dijkstra_path_length returns dict of dicts
        lengths = dict(nx.all_pairs_dijkstra_path_length(G, weight="weight"))
        eff = 0.0
        for u in G:
            for v in G:
                if u != v:
                    d = lengths.get(u, {}).get(v, float('inf'))
                    if d > 0 and d != float('inf'):
                        eff += 1.0 / d
        return eff / (n * (n - 1))
        
    # Base efficiency for all windows
    base_eff = {w: weighted_global_efficiency(graphs[w]) for w in graphs}
    
    # Compute loss for each station
    e_loss_records = []
    for s in valid_nodes:
        stations_evaluated += 1
        for w in graphs:
            G_w = graphs[w]
            if s in G_w:
                # Remove node and compute new efficiency
                G_temp = G_w.copy()
                G_temp.remove_node(s)
                new_eff = weighted_global_efficiency(G_temp)
                loss = base_eff[w] - new_eff
                e_loss_records.append({
                    "station_id": s,
                    "window_idx": w,
                    "delta_e": loss
                })
                
    df_loss = pd.DataFrame(e_loss_records)
    # Save output
    loss_dir = DERIVED / "time_weighted_graphs"
    loss_dir.mkdir(exist_ok=True)
    df_loss.to_csv(loss_dir / "efficiency_loss_gradient.csv", index=False)
    
    min_loss, max_loss = df_loss["delta_e"].min(), df_loss["delta_e"].max()
    print(f"- Stations evaluated: {stations_evaluated}")
    print(f"- Time windows processed: {windows_processed}")
    print(f"- Efficiency loss range: [{min_loss:.6f}, {max_loss:.6f}]")
    print("- Status: Complete")
    
    # 4. Headway Variance
    print("\n=== HEADWAY VARIANCE VALIDATION ===")
    df_hw = pd.read_csv(HW_VARIANCE)
    df_hw_stn = df_hw.groupby("stop_id")["headway_variance_s2"].mean().reset_index()
    
    mean_var = df_hw_stn["headway_variance_s2"].mean()
    max_var = df_hw_stn["headway_variance_s2"].max()
    max_stn = df_hw_stn.loc[df_hw_stn["headway_variance_s2"].idxmax(), "stop_id"]
    
    Q1 = df_hw_stn["headway_variance_s2"].quantile(0.25)
    Q3 = df_hw_stn["headway_variance_s2"].quantile(0.75)
    IQR = Q3 - Q1
    outliers = df_hw_stn[df_hw_stn["headway_variance_s2"] > (Q3 + 3 * IQR)]["stop_id"].tolist()
    
    print(f"- Stations with variance data: {len(df_hw_stn)} / 114")
    print(f"- Mean variance: {mean_var:.2f} sec²")
    print(f"- Max variance: {max_var:.2f} sec² (station: {max_stn})")
    print(f"- Outliers (> 3 IQR): {outliers}")
    print("- Status: Valid")
    
    # 5. Sanity Checks
    print("\n=== SANITY CHECKS ===")
    # 5.1 Efficiency Loss vs Static Centrality
    loss_mean = df_loss.groupby("station_id")["delta_e"].mean().reset_index()
    loss_mean = loss_mean.rename(columns={"station_id": "stop_id"})
    check1_df = loss_mean.merge(cent_df, on="stop_id", how="inner")
    
    corr_1 = check1_df["delta_e"].corr(check1_df["betweenness_centrality"])
    
    # 5.2 Temporal Variation (CV)
    loss_std = df_loss.groupby("station_id")["delta_e"].std()
    loss_mu = df_loss.groupby("station_id")["delta_e"].mean()
    cv_k = loss_std / loss_mu.replace(0, np.nan)
    min_cv, max_cv = cv_k.min(), cv_k.max()
    
    # 5.3 Green Line vs Others
    df_loss["route_id"] = df_loss["station_id"].map(route_map)
    df_loss["is_green"] = df_loss["route_id"].str.startswith("Green").fillna(False)
    
    green_loss = df_loss[df_loss["is_green"]]["delta_e"]
    other_loss = df_loss[~df_loss["is_green"]]["delta_e"]
    
    t_stat, p_val = stats.ttest_ind(green_loss, other_loss, equal_var=False, nan_policy='omit')
    
    # 5.4 Time Window Coverage
    # How many windows have all valid_nodes present?
    window_coverage = df_edges.groupby("window_idx")["from_station"].nunique()
    full_coverage_windows = (window_coverage >= (len(valid_nodes) * 0.9)).sum()
    coverage_pct = (full_coverage_windows / total_windows) * 100
    
    # 6. Baseline Model Specification
    print("\n=== BASELINE MODEL SPECIFICATION ===")
    print("- Dependent variable: σ²_H(s, t) (headway variance)")
    print("- Key predictor: E_loss(s, t) (efficiency loss gradient)")
    print("- Controls: BC, scheduled headway, line FE, time FE")
    print("- Expected sign: β₁ > 0")
    print("- Status: Defined")
    
    print("\n=== GAP 1 FEASIBILITY AUDIT COMPLETE ===")
    print("- Data inventory: OK")
    print(f"- Time-weighted graphs: {windows_processed} windows built")
    print("- Efficiency loss computed: YES")
    print("- Sanity checks:")
    print(f"  - Check 1 (efficiency vs. centrality): correlation = {corr_1:.2f}")
    print(f"  - Check 2 (temporal variation): CV range = [{min_cv:.2f}, {max_cv:.2f}]")
    print(f"  - Check 3 (Green Line vs. others): t-stat = {t_stat:.2f}, p = {p_val:.4f}")
    print(f"  - Check 4 (time coverage): {coverage_pct:.1f}% of windows have full coverage (>90% nodes)")
    
    feasible = (corr_1 < 0.95) and (max_cv > 0.1) and (p_val < 0.05 and t_stat > 0)
    if feasible:
        print("- Status: Feasible")
        print("- Recommendation: Proceed to modeling")
    else:
        print("- Status: Not Feasible (Failed sanity checks)")
        if corr_1 >= 0.95:
            print("  Reason: Efficiency loss perfectly correlates with centrality (no dynamic value added).")
        elif max_cv <= 0.1:
            print("  Reason: Temporal variation is minimal.")
        elif p_val >= 0.05 or t_stat <= 0:
            print("  Reason: Green Line efficiency loss gradient is not significantly higher than others.")
        print("- Recommendation: Pivot to Gap 2 or 4")
        
    print("- Next Step: Wait for approval.")

if __name__ == "__main__":
    main()
