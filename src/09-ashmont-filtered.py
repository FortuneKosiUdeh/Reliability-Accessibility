"""
09-ashmont-filtered.py
======================
Shallow dive: filter out tracking anomalies (>7200s headways) and recompute spatial analysis.
"""

import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import contextily as cx
from thefuzz import process
import duckdb
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data/derived/mbta_network"

SURVEY_FILE = ROOT / "data/raw/MBTA_2025_System-Wide_Passenger_Survey_8192444410366546040.csv"
STATIONS_FILE = DERIVED / "stations_with_acs.csv"
LAMP_CACHE = ROOT / "data/lamp_cache.parquet"

def get_survey_weights():
    survey = pd.read_csv(SURVEY_FILE)
    survey_rt = survey[survey['service_mode'].str.contains('Rapid Transit', na=False)]
    survey_ridership = survey_rt[survey_rt['measure_group'] == 'Trip Purpose and Frequency']
    
    station_n = survey_ridership.groupby('reporting_group')['n'].sum().reset_index()
    station_n.columns = ['reporting_group', 'survey_n']
    groups = station_n['reporting_group'].unique()
    
    stations = pd.read_csv(STATIONS_FILE)
    
    mapped_groups = []
    for stop_name in stations['station_name']:
        best_match, score = process.extractOne(stop_name, groups)
        if score >= 60: 
            mapped_groups.append(best_match)
        else:
            mapped_groups.append(None)
            
    stations['reporting_group'] = mapped_groups
    group_counts = stations.groupby('reporting_group').size().reset_index(name='station_count')
    stations = stations.merge(station_n, on='reporting_group', how='left')
    stations = stations.merge(group_counts, on='reporting_group', how='left')
    stations['station_weight'] = stations['survey_n'] / stations['station_count']
    
    return stations.dropna(subset=['station_weight'])

def main():
    print("=== PIVOT TO SPATIAL ANALYSIS: FILTERED PASSENGER-WEIGHTED VARIANCE ===")
    stations = get_survey_weights()
    
    # 1. Filtered Variance for ALL stations
    print("- Aggregating FILTERED headway variance from LAMP cache (cap 7200s)...")
    q_all = f"""
    SELECT 
        parent_station AS station_id,
        AVG(VAR_SAMP_headway) AS mean_headway_variance
    FROM (
        SELECT 
            parent_station,
            FLOOR(stop_departure_sec / 900) AS time_window_id,
            VAR_SAMP(headway_trunk_seconds) AS VAR_SAMP_headway
        FROM parquet_scan('{LAMP_CACHE}')
        WHERE YEAR(service_date) = 2024
          AND headway_trunk_seconds IS NOT NULL
          AND headway_trunk_seconds <= 7200
        GROUP BY 1, 2
        HAVING COUNT(*) > 1
    )
    GROUP BY 1
    """
    variance_all = duckdb.query(q_all).df()
    
    df = stations.merge(variance_all, left_on='station_id', right_on='station_id', how='inner')
    df['weighted_variance'] = df['mean_headway_variance'] * df['station_weight']
    
    # 2. Diagnostic Metrics for Reference Groups
    target_names = [
        "Ashmont", 
        "Alewife", "Oak Grove", "Wonderland", "Forest Hills", "Bowdoin", "Heath Street",
        "Shawmut", "Savin Hill",
        "North Station", "JFK/UMass", "Harvard"
    ]
    mapping = {}
    for name in target_names:
        match = stations[stations['station_name'].str.contains(name, case=False, na=False)]
        if not match.empty:
            mapping[name] = match.iloc[0]['station_id']
    id_to_name = {v: k for k, v in mapping.items()}
    in_clause = ", ".join([f"'{s}'" for s in mapping.values()])
    
    q_diag = f"""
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
      AND headway_trunk_seconds <= 7200
    GROUP BY 1
    """
    diag_df = duckdb.query(q_diag).df()
    diag_df['CV'] = diag_df['std_hw'] / diag_df['mean_hw']
    diag_df['Station'] = diag_df['parent_station'].map(id_to_name)
    
    group_map = {
        "Ashmont": "Target",
        "Alewife": "Other Terminals",
        "Oak Grove": "Other Terminals",
        "Wonderland": "Other Terminals",
        "Forest Hills": "Other Terminals",
        "Bowdoin": "Other Terminals",
        "Heath Street": "Other Terminals",
        "Shawmut": "Upstream Peers",
        "Savin Hill": "Upstream Peers",
        "North Station": "High-Volume Baseline",
        "JFK/UMass": "High-Volume Baseline",
        "Harvard": "High-Volume Baseline"
    }
    diag_df['Group'] = diag_df['Station'].map(group_map)
    
    # Merge survey weight into diag_df
    weight_map = df.set_index('station_name')['station_weight'].to_dict()
    # Handle substring matches
    def get_w(station):
        for k, v in weight_map.items():
            if station.lower() in k.lower():
                return v
        return np.nan
    diag_df['Survey_Weight'] = diag_df['Station'].apply(get_w)
    
    diag_df = diag_df[['Group', 'Station', 'var_hw', 'CV', 'median_hw', 'p95_hw', 'Survey_Weight']]
    group_order = {"Target": 1, "Other Terminals": 2, "Upstream Peers": 3, "High-Volume Baseline": 4}
    diag_df['order'] = diag_df['Group'].map(group_order)
    diag_df = diag_df.sort_values(['order', 'var_hw'], ascending=[True, False]).drop(columns=['order'])
    
    # Print Diagnostic Table
    print("\n=== FILTERED DIAGNOSTIC TABLE (MAX HEADWAY = 7200s) ===")
    header = f"{'Group':<22} | {'Station':<15} | {'Variance (s²)':<15} | {'CV':<6} | {'Median':<8} | {'95th %ile':<9} | {'Survey Weight'}"
    print("-" * len(header))
    print(header)
    print("-" * len(header))
    for _, row in diag_df.iterrows():
        print(f"{row['Group']:<22} | {row['Station']:<15} | {row['var_hw']:<15.1f} | {row['CV']:<6.2f} | {row['median_hw']:<8.1f} | {row['p95_hw']:<9.1f} | {row['Survey_Weight']:.1f}")
    
    # Print Corrected Top 10
    print("\n=== CORRECTED TOP 10 STATIONS BY PASSENGER-WEIGHTED VARIANCE ===")
    top10 = df.sort_values('weighted_variance', ascending=False).head(10)
    t_header = f"{'Station Name':<30} | {'Variance (s²)':<15} | {'Survey Weight':<15} | {'Weighted Var'}"
    print("-" * len(t_header))
    print(t_header)
    print("-" * len(t_header))
    for _, row in top10.iterrows():
        print(f"{row['station_name']:<30} | {row['mean_headway_variance']:<15.1f} | {row['station_weight']:<15.1f} | {row['weighted_variance']:.1f}")
    
    # Generate Spatial Map
    print("\n- Generating filtered spatial map...")
    gdf = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.lon, df.lat), crs="EPSG:4326")
    gdf = gdf.to_crs(epsg=3857)
    fig, ax = plt.subplots(figsize=(12, 12))
    sizes = (gdf['station_weight'] / gdf['station_weight'].max()) * 800 + 20
    scatter = ax.scatter(gdf.geometry.x, gdf.geometry.y, s=sizes, c=gdf['mean_headway_variance'], 
                         cmap='inferno', alpha=0.8, edgecolor='white', linewidth=0.5)
    cx.add_basemap(ax, source=cx.providers.CartoDB.DarkMatter)
    cbar = plt.colorbar(scatter, ax=ax, shrink=0.5, label='Mean Headway Variance (sec²)')
    cbar.ax.yaxis.label.set_color('white')
    cbar.ax.tick_params(colors='white')
    plt.title("MBTA Rapid Transit: Passenger-Weighted Headway Variance (Filtered)", color='white', size=16)
    plt.axis('off')
    map_path = DERIVED / "passenger_variance_map_filtered.png"
    fig.patch.set_facecolor('black')
    plt.savefig(map_path, bbox_inches='tight', dpi=300, facecolor='black')
    
    # Final Verdict
    print(f"- Map successfully saved to: {map_path}")
    print("\n=== FINAL VERDICT ===")
    ashmont_median = diag_df[(diag_df['Station'] == 'Ashmont')]['median_hw'].values[0]
    ashmont_rank = df.sort_values('weighted_variance', ascending=False)['station_name'].tolist().index('Ashmont') + 1 if 'Ashmont' in df['station_name'].values else 999
    
    if ashmont_median < 1800 and ashmont_rank > 1:
        print("Verdict: Artifact Confirmed - Ashmont's variance drops to normal terminal levels after filtering tracking failures >2 hours, confirming the anomaly was a data artifact. Focus analysis on Heath Street and core high-volume hubs.")
    elif ashmont_rank <= 5:
        print("Verdict: Genuine Terminal Effect - Even after filtering tracking artifacts, Ashmont remains a top driver of structural passenger delay.")
    else:
        print("Verdict: Trivial - Ashmont is no longer a significant structural driver. Pivot focus completely.")

if __name__ == "__main__":
    main()
