"""
17-circuity-regression.py
=========================
Test the hypothesis that segment circuity predicts scheduled operating speed on
MBTA Green Line surface branches (B, C, E).

Steps:
1. Compute segment route_dist_m and sl_dist_m.
2. Compute scheduled travel time from stop_times.txt.
3. Compute scheduled_speed = route_dist_m / scheduled_time_s.
4. Run OLS regression with HC3 robust SEs.
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
from pathlib import Path
from math import radians, cos, sin, asin, sqrt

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
    lats = sh['shape_pt_lat'].values
    lons = sh['shape_pt_lon'].values
    diffs = haversine_m(lats[:-1], lons[:-1], lats[1:], lons[1:])
    cum = np.concatenate([[0], np.cumsum(diffs)])
    sh = sh.copy()
    sh['cum_dist_m'] = cum
    return sh

def stop_cum_dist(stop_lat, stop_lon, sh_with_cum):
    dists = haversine_m(stop_lat, stop_lon,
                        sh_with_cum['shape_pt_lat'].values,
                        sh_with_cum['shape_pt_lon'].values)
    idx = np.argmin(dists)
    return sh_with_cum['cum_dist_m'].iloc[idx]

def parse_time_seconds(t_str):
    if pd.isna(t_str): return np.nan
    parts = t_str.split(':')
    return int(parts[0])*3600 + int(parts[1])*60 + int(parts[2])

print("Loading GTFS...")
routes     = pd.read_csv(f'{GTFS}/routes.txt')
trips      = pd.read_csv(f'{GTFS}/trips.txt', low_memory=False)
stop_times = pd.read_csv(f'{GTFS}/stop_times.txt', low_memory=False)
shapes     = pd.read_csv(f'{GTFS}/shapes.txt')
stops      = pd.read_csv(f'{GTFS}/stops.txt')

SURFACE_ROUTES = ['Green-B', 'Green-C', 'Green-E']
gl_trips = trips[trips['route_id'].isin(SURFACE_ROUTES)][['route_id','trip_id','shape_id', 'service_id']].drop_duplicates()

# Pick the weekday schedule (simplification to get a consistent representative sample)
# Usually 'Weekday' or '1' is in service_id. Let's just pick one trip per route per hour
# Actually, let's just grab all valid trips for these routes and sample down if needed.
# To compute scheduled speed reliably, we just need the difference in arrival_time for consecutive stops.
# Let's take all trips for these routes.
st = stop_times[stop_times['trip_id'].isin(gl_trips['trip_id'])].copy()
st = st.merge(gl_trips, on='trip_id', how='left')
st = st.merge(stops[['stop_id','stop_lat','stop_lon']], on='stop_id', how='left')

# Convert times
st['arr_s'] = st['arrival_time'].apply(parse_time_seconds)
st['dep_s'] = st['departure_time'].apply(parse_time_seconds)

# Sort strictly by trip_id and stop_sequence
st = st.sort_values(['trip_id', 'stop_sequence']).reset_index(drop=True)

# Build cumulative distances for shapes to avoid doing it per trip
print("Building shape distances...")
shape_cums = {}
unique_shapes = gl_trips['shape_id'].unique()
for shid in unique_shapes:
    sh = shapes[shapes['shape_id'] == shid].sort_values('shape_pt_sequence').reset_index(drop=True)
    if len(sh) > 0:
        shape_cums[shid] = build_shape_cum_dist(sh)

print("Calculating segment metrics for all trips...")
# Shift to get next stop on the same trip
st['next_trip_id'] = st['trip_id'].shift(-1)
st['next_stop_id'] = st['stop_id'].shift(-1)
st['next_arr_s']   = st['arr_s'].shift(-1)
st['next_lat']     = st['stop_lat'].shift(-1)
st['next_lon']     = st['stop_lon'].shift(-1)

# Only keep valid consecutive stops on the SAME trip
valid_segs = st[st['trip_id'] == st['next_trip_id']].copy()

# Calculate time difference
valid_segs['travel_time_s'] = valid_segs['next_arr_s'] - valid_segs['dep_s']
# Drop negative or zero times, or huge times (layovers)
valid_segs = valid_segs[(valid_segs['travel_time_s'] > 10) & (valid_segs['travel_time_s'] < 600)].copy()

# Peak period flag: 7-9am (25200-32400s) or 4-6pm (57600-64800s)
valid_segs['is_peak'] = valid_segs['dep_s'].apply(
    lambda x: 1 if ((x >= 25200 and x <= 32400) or (x >= 57600 and x <= 64800)) else 0
)

# To avoid massive redundancy and slow distance calculation, we aggregate to unique segments first
# Segment is defined by (route_id, shape_id, from_stop, to_stop)
seg_def = valid_segs[['route_id', 'shape_id', 'stop_id', 'next_stop_id', 'stop_lat', 'stop_lon', 'next_lat', 'next_lon']].drop_duplicates()

print(f"Unique segment geometries to process: {len(seg_def)}")
dist_records = []
for _, row in seg_def.iterrows():
    shid = row['shape_id']
    if shid not in shape_cums: continue
    sh_cum = shape_cums[shid]
    
    c0 = stop_cum_dist(row['stop_lat'], row['stop_lon'], sh_cum)
    c1 = stop_cum_dist(row['next_lat'], row['next_lon'], sh_cum)
    route_dist = abs(c1 - c0)
    sl_dist = haversine_m(row['stop_lat'], row['stop_lon'], row['next_lat'], row['next_lon'])
    
    if route_dist < 10 or sl_dist < 10: continue
    
    circuity = (route_dist / sl_dist) - 1.0
    if 0 <= circuity <= 2:
        dist_records.append({
            'route_id': row['route_id'],
            'shape_id': row['shape_id'],
            'stop_id': row['stop_id'],
            'next_stop_id': row['next_stop_id'],
            'route_dist_m': route_dist,
            'sl_dist_m': sl_dist,
            'circuity': circuity
        })

dist_df = pd.DataFrame(dist_records)

# Merge back to the trip-level segments
final_segs = valid_segs.merge(dist_df, on=['route_id', 'shape_id', 'stop_id', 'next_stop_id'], how='inner')

# Calculate speed (m/s)
final_segs['speed_ms'] = final_segs['route_dist_m'] / final_segs['travel_time_s']
# Filter out crazy speeds (> 30 m/s = ~67 mph on Green Line is wrong)
final_segs = final_segs[final_segs['speed_ms'] < 30]

print(f"Final valid segment observations (trip-segments): {len(final_segs)}")

# Let's aggregate to the segment-peak level to reduce noise from exact same schedules
agg = final_segs.groupby(['route_id', 'stop_id', 'next_stop_id', 'is_peak']).agg({
    'speed_ms': 'mean',
    'circuity': 'first',
    'route_dist_m': 'first'
}).reset_index()

print(f"Aggregated segment observations for regression: {len(agg)}")

# Set E as reference for line_branch
# We'll use Patsy formula: speed_ms ~ circuity + C(route_id, Treatment('Green-E')) + is_peak
mod = smf.ols("speed_ms ~ circuity + C(route_id, Treatment('Green-E')) + is_peak", data=agg)
res = mod.fit(cov_type="HC3")

print("\n=== REGRESSION RESULTS ===")
print(res.summary())

# Plot
plt.figure(figsize=(10, 6))
colors = {'Green-B': '#4e79a7', 'Green-C': '#59a14f', 'Green-E': '#e15759'}
for r in ['Green-B', 'Green-C', 'Green-E']:
    subset = agg[agg['route_id'] == r]
    plt.scatter(subset['circuity'], subset['speed_ms'], label=r, color=colors[r], alpha=0.6, edgecolors='w')

# Add overall regression line (controlling for branch mean, just show simple bivariate for visual)
# We plot the bivariate regression line
slope, intercept = np.polyfit(agg['circuity'], agg['speed_ms'], 1)
x_vals = np.array([agg['circuity'].min(), agg['circuity'].max()])
plt.plot(x_vals, slope * x_vals + intercept, color='k', linestyle='--', label=f'Trend (slope={slope:.2f})')

plt.title('Scheduled Speed vs. Segment Circuity (Green Line Surface Branches)')
plt.xlabel('Circuity [(Route Distance / Straight-Line) - 1]')
plt.ylabel('Scheduled Speed (m/s)')
plt.legend()
plt.grid(True, alpha=0.3)

out_png = DERIVED / 'circuity_speed_scatter.png'
plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.close()

print(f"\nSaved scatterplot to {out_png}")

circ_p = res.pvalues['circuity']
circ_b = res.params['circuity']
if circ_b < 0 and circ_p < 0.05:
    print("\n✅ VERDICT: Hypothesis supported. Higher circuity significantly predicts slower scheduled speeds.")
else:
    print("\n❌ VERDICT: Hypothesis NOT supported. Circuity does not significantly predict slower speeds (or effect is positive).")
