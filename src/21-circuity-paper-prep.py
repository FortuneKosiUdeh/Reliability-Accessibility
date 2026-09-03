"""
21-circuity-paper-prep.py
=========================
Final consolidated script to generate all tables and figures for the 
"Geometric Speed Penalty (Circuity)" paper on the MBTA Green Line.
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

GTFS = 'data/raw/gtfs/gtfs_extracted'
DERIVED = Path('data/derived/mbta_network')

def haversine_m(lat1, lon1, lat2, lon2):
    R = 6371000
    phi1, phi2 = np.radians(np.array(lat1)), np.radians(np.array(lat2))
    dphi = np.radians(np.array(lat2) - np.array(lat1))
    dlam = np.radians(np.array(lon2) - np.array(lon1))
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))

def build_shape_cum_dist(sh):
    lats, lons = sh['shape_pt_lat'].values, sh['shape_pt_lon'].values
    diffs = haversine_m(lats[:-1], lons[:-1], lats[1:], lons[1:])
    sh = sh.copy()
    sh['cum_dist_m'] = np.concatenate([[0], np.cumsum(diffs)])
    return sh

def stop_cum_dist(stop_lat, stop_lon, sh_with_cum):
    dists = haversine_m(stop_lat, stop_lon,
                        sh_with_cum['shape_pt_lat'].values,
                        sh_with_cum['shape_pt_lon'].values)
    return sh_with_cum['cum_dist_m'].iloc[np.argmin(dists)]

def parse_time_seconds(t_str):
    if pd.isna(t_str): return np.nan
    p = t_str.split(':')
    return int(p[0])*3600 + int(p[1])*60 + int(p[2])

print("1. Loading and mapping GTFS data...")
routes     = pd.read_csv(f'{GTFS}/routes.txt')
trips      = pd.read_csv(f'{GTFS}/trips.txt', low_memory=False)
stop_times = pd.read_csv(f'{GTFS}/stop_times.txt', low_memory=False)
shapes     = pd.read_csv(f'{GTFS}/shapes.txt')
stops      = pd.read_csv(f'{GTFS}/stops.txt')

gl_trips = trips[trips['route_id'].isin(['Green-B', 'Green-C', 'Green-E'])][['route_id','trip_id','shape_id']].drop_duplicates()
st = stop_times[stop_times['trip_id'].isin(gl_trips['trip_id'])].merge(gl_trips, on='trip_id', how='left').merge(stops[['stop_id','stop_lat','stop_lon']], on='stop_id', how='left')

st['arr_s'] = st['arrival_time'].apply(parse_time_seconds)
st['dep_s'] = st['departure_time'].apply(parse_time_seconds)
st = st.sort_values(['trip_id', 'stop_sequence']).reset_index(drop=True)

shape_cums = {shid: build_shape_cum_dist(shapes[shapes['shape_id'] == shid].sort_values('shape_pt_sequence')) for shid in gl_trips['shape_id'].unique()}

st['next_trip_id'] = st['trip_id'].shift(-1)
st['next_stop_id'] = st['stop_id'].shift(-1)
st['next_arr_s']   = st['arr_s'].shift(-1)
st['next_lat']     = st['stop_lat'].shift(-1)
st['next_lon']     = st['stop_lon'].shift(-1)

valid_segs = st[st['trip_id'] == st['next_trip_id']].copy()
valid_segs['travel_time_s'] = valid_segs['next_arr_s'] - valid_segs['dep_s']
valid_segs = valid_segs[(valid_segs['travel_time_s'] > 10) & (valid_segs['travel_time_s'] < 600)].copy()

# Define peak hours
valid_segs['is_peak'] = valid_segs['dep_s'].apply(lambda x: 1 if ((25200 <= x <= 32400) or (57600 <= x <= 64800)) else 0)

# Compute distances for unique segments to save time
seg_def = valid_segs[['route_id', 'shape_id', 'stop_id', 'next_stop_id', 'stop_lat', 'stop_lon', 'next_lat', 'next_lon']].drop_duplicates()
dist_records = []
for _, row in seg_def.iterrows():
    if row['shape_id'] not in shape_cums: continue
    sh_cum = shape_cums[row['shape_id']]
    route_dist = abs(stop_cum_dist(row['next_lat'], row['next_lon'], sh_cum) - stop_cum_dist(row['stop_lat'], row['stop_lon'], sh_cum))
    sl_dist = haversine_m(row['stop_lat'], row['stop_lon'], row['next_lat'], row['next_lon'])
    
    if route_dist < 10 or sl_dist < 10: continue
    circuity = (route_dist / sl_dist) - 1.0
    if 0 <= circuity <= 2:
        dist_records.append({'route_id': row['route_id'], 'shape_id': row['shape_id'], 'stop_id': row['stop_id'], 'next_stop_id': row['next_stop_id'], 'route_dist_m': route_dist, 'sl_dist_m': sl_dist, 'circuity': circuity})

final_segs = valid_segs.merge(pd.DataFrame(dist_records), on=['route_id', 'shape_id', 'stop_id', 'next_stop_id'], how='inner')
final_segs['speed_ms'] = final_segs['route_dist_m'] / final_segs['travel_time_s']
final_segs = final_segs[final_segs['speed_ms'] < 20] # Filter impossible speeds

# Aggregate to segment-peak level
agg = final_segs.groupby(['route_id', 'stop_id', 'next_stop_id', 'is_peak']).agg({
    'speed_ms': 'mean',
    'circuity': 'first',
    'route_dist_m': 'first'
}).reset_index()
agg['speed_mph'] = agg['speed_ms'] * 2.23694

# Save dataset
agg.to_csv(DERIVED / 'circuity_regression_data.csv', index=False)

print("\n2. Computing Summary Statistics...")
summary = agg.groupby('route_id')[['circuity', 'speed_mph', 'route_dist_m']].mean().round(3)
summary['N_segments'] = agg.groupby('route_id').size()
print(summary)

print("\n3. Running Regression...")
mod = smf.ols("speed_mph ~ circuity + C(route_id, Treatment('Green-B')) + is_peak", data=agg)
res = mod.fit(cov_type="HC3")
print(res.summary().tables[1])
print(f"R-squared: {res.rsquared:.3f}")

print("\n4. Generating Publication Plot...")
plt.figure(figsize=(8, 6))
sns.set_theme(style="whitegrid")
colors = {'Green-B': '#4e79a7', 'Green-C': '#59a14f', 'Green-E': '#e15759'}

# Scatter
for route in ['Green-B', 'Green-C', 'Green-E']:
    subset = agg[agg['route_id'] == route]
    plt.scatter(subset['circuity'], subset['speed_mph'], label=route.replace('Green-', 'Branch '), color=colors[route], alpha=0.7, s=50, edgecolors='w')

# Trendline
slope, intercept = np.polyfit(agg['circuity'], agg['speed_mph'], 1)
x_vals = np.array([agg['circuity'].min(), agg['circuity'].max()])
plt.plot(x_vals, slope * x_vals + intercept, color='black', linestyle='--', linewidth=2, label=f'System Trend (β = {res.params["circuity"]:.1f} mph)')

plt.title('The Geometric Speed Penalty\nCircuity vs. Scheduled Speed on MBTA Surface Light Rail', fontsize=12, fontweight='bold', pad=15)
plt.xlabel('Segment Circuity\n[(Route Distance / Straight-Line Distance) - 1]', fontsize=11)
plt.ylabel('Scheduled Operating Speed (mph)', fontsize=11)
plt.legend(frameon=True, facecolor='white', framealpha=1)
plt.xlim(left=-0.01)

out_plot = DERIVED / 'circuity_publication_plot.png'
plt.savefig(out_plot, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved plot to {out_plot}")
print("\nDone. Data and computations ready for the paper.")
