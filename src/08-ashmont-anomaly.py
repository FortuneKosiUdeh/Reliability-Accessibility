"""
08-ashmont-anomaly.py
=====================
Pre-mortem diagnostic on the Ashmont Anomaly.
"""

import pandas as pd
import numpy as np
import duckdb
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAMP_CACHE = ROOT / "data/lamp_cache.parquet"
STATIONS_FILE = ROOT / "data/derived/mbta_network/stations_with_acs.csv"

def get_station_id_map():
    stations = pd.read_csv(STATIONS_FILE)
    # We want these specific stations:
    target_names = [
        "Ashmont", 
        "Alewife", "Oak Grove", "Wonderland", "Forest Hills", "Bowdoin", "Riverside", "Heath Street",
        "Shawmut", "Savin Hill",
        "North Station", "JFK/UMass", "Harvard"
    ]
    
    mapping = {}
    for name in target_names:
        # Exact or contains
        match = stations[stations['station_name'].str.contains(name, case=False, na=False)]
        if not match.empty:
            mapping[name] = match.iloc[0]['station_id']
    return mapping

def main():
    print("=== ASHMONT ANOMALY DIAGNOSTIC ===")
    
    mapping = get_station_id_map()
    # Reverse mapping for display
    id_to_name = {v: k for k, v in mapping.items()}
    station_ids = list(mapping.values())
    
    # Construct comma-separated string for SQL IN clause
    in_clause = ", ".join([f"'{s}'" for s in station_ids])
    
    # We want Variance, Mean, Median, 95th Percentile
    q = f"""
    SELECT 
        parent_station,
        AVG(headway_trunk_seconds) AS mean_hw,
        VAR_SAMP(headway_trunk_seconds) AS var_hw,
        STDDEV_SAMP(headway_trunk_seconds) AS std_hw,
        MEDIAN(headway_trunk_seconds) AS median_hw,
        QUANTILE_CONT(headway_trunk_seconds, 0.95) AS p95_hw
    FROM parquet_scan('{LAMP_CACHE}')
    WHERE YEAR(service_date) = 2024
      AND parent_station IN ({in_clause})
      AND headway_trunk_seconds IS NOT NULL
    GROUP BY 1
    """
    
    df = duckdb.query(q).df()
    
    # Calculate CV
    df['CV'] = df['std_hw'] / df['mean_hw']
    df['Station'] = df['parent_station'].map(id_to_name)
    
    # Categorize Groups
    group_map = {
        "Ashmont": "Target",
        "Alewife": "Other Terminals",
        "Oak Grove": "Other Terminals",
        "Wonderland": "Other Terminals",
        "Forest Hills": "Other Terminals",
        "Bowdoin": "Other Terminals",
        "Riverside": "Other Terminals",
        "Heath Street": "Other Terminals",
        "Shawmut": "Upstream Peers",
        "Savin Hill": "Upstream Peers",
        "North Station": "High-Volume Baseline",
        "JFK/UMass": "High-Volume Baseline",
        "Harvard": "High-Volume Baseline"
    }
    df['Group'] = df['Station'].map(group_map)
    
    df = df[['Group', 'Station', 'var_hw', 'CV', 'median_hw', 'p95_hw']]
    
    # Sort for display
    group_order = {"Target": 1, "Other Terminals": 2, "Upstream Peers": 3, "High-Volume Baseline": 4}
    df['order'] = df['Group'].map(group_order)
    df = df.sort_values(['order', 'var_hw'], ascending=[True, False]).drop(columns=['order'])
    
    # Print Table
    header = f"{'Group':<22} | {'Station':<15} | {'Variance (s²)':<15} | {'CV':<6} | {'Median':<8} | {'95th %ile'}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    
    for _, row in df.iterrows():
        print(f"{row['Group']:<22} | {row['Station']:<15} | {row['var_hw']:<15.1f} | {row['CV']:<6.2f} | {row['median_hw']:<8.1f} | {row['p95_hw']:.1f}")
    
    # DECISION LOGIC
    ashmont = df[df['Station'] == 'Ashmont'].iloc[0]
    other_terms = df[df['Group'] == 'Other Terminals']
    upstream = df[df['Group'] == 'Upstream Peers']
    
    # Conditions
    cv_in_range = other_terms['CV'].min() * 0.8 <= ashmont['CV'] <= other_terms['CV'].max() * 1.2
    p95_in_range = other_terms['p95_hw'].min() * 0.8 <= ashmont['p95_hw'] <= other_terms['p95_hw'].max() * 1.2
    
    var_uniquely_high = ashmont['var_hw'] > other_terms['var_hw'].max() * 1.5
    upstream_lower = upstream['var_hw'].max() < ashmont['var_hw'] * 0.1
    
    median_normal = ashmont['median_hw'] < 1200 # 20 mins
    p95_extreme = ashmont['p95_hw'] > 5 * ashmont['median_hw']
    
    print("\n=== CLASSIFICATION ===")
    
    if cv_in_range and p95_in_range:
        print("Path A (Terminal Artifact)")
        print("Recommendation: Stop. Ashmont because CV and 95th percentile are structurally consistent with other terminals, making the raw variance a pure artifact of low mean headway and terminal scheduling.")
    elif var_uniquely_high and upstream_lower:
        print("Path B (Interlining / Branch Effect)")
        print("Recommendation: Shallow Investigate Ashmont because its variance is uniquely massive compared to other terminals, yet disappears at immediate upstream nodes like Savin Hill.")
    elif median_normal and p95_extreme:
        print("Path C (Catastrophic Tail Events)")
        print("Recommendation: Shallow Investigate Ashmont because its median headway is normal but the 95th percentile suggests massive tail events driving the variance.")
    else:
        print("Path D (Genuine Operational Black Hole)")
        print("Recommendation: Deep Dive Ashmont because the variance is systemic across percentiles, indicating a chronic structural failure at this specific node.")

if __name__ == "__main__":
    main()
