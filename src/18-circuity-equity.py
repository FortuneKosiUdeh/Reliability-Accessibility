"""
18-circuity-equity.py
=====================
Test the equity connection: do slow, circuitous Green Line segments
disproportionately run through higher-poverty neighborhoods?

Steps:
1. Load segment-level circuity dataset (re-computed or from memory)
2. Map stop_id to parent_station via stops.txt
3. Map parent_station to poverty_rate via h1_regression_data.csv
4. Run OLS regressions (with and without branch FEs)
5. Compute quartile means
6. Plot scatterplot and bar chart
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from pathlib import Path

# --- 1. Re-calculate segments (from script 17) ---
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

GTFS = 'data/raw/gtfs/gtfs_extracted'
DERIVED = Path('data/derived/mbta_network')

print("Loading GTFS...")
trips      = pd.read_csv(f'{GTFS}/trips.txt', low_memory=False)
stop_times = pd.read_csv(f'{GTFS}/stop_times.txt', low_memory=False)
shapes     = pd.read_csv(f'{GTFS}/shapes.txt')
stops      = pd.read_csv(f'{GTFS}/stops.txt')

SURFACE_ROUTES = ['Green-B', 'Green-C', 'Green-E']
gl_trips = trips[trips['route_id'].isin(SURFACE_ROUTES)][['route_id','trip_id','shape_id']].drop_duplicates()

# Pick one representative trip per branch (longest shape)
shape_sizes = shapes.groupby('shape_id').size().reset_index(name='n_pts')
gl_trips = gl_trips.merge(shape_sizes, on='shape_id')
rep_trips = gl_trips.sort_values('n_pts', ascending=False).groupby('route_id').first().reset_index()

records = []
for _, row in rep_trips.iterrows():
    route_id, trip_id, shape_id = row['route_id'], row['trip_id'], row['shape_id']
    sh = shapes[shapes['shape_id'] == shape_id].sort_values('shape_pt_sequence').reset_index(drop=True)
    sh = build_shape_cum_dist(sh)

    st = stop_times[stop_times['trip_id'] == trip_id].copy()
    st = st.merge(stops[['stop_id','stop_lat','stop_lon', 'parent_station']], on='stop_id', how='left')
    st = st.sort_values('stop_sequence').reset_index(drop=True)
    st['cum_dist_m'] = st.apply(lambda r: stop_cum_dist(r.stop_lat, r.stop_lon, sh), axis=1)

    for i in range(len(st) - 1):
        r0, r1 = st.iloc[i], st.iloc[i+1]
        sl_dist    = haversine_m(r0.stop_lat, r0.stop_lon, r1.stop_lat, r1.stop_lon)
        route_dist = abs(r1.cum_dist_m - r0.cum_dist_m)
        if sl_dist < 10 or route_dist < 10: continue
        
        circuity = (route_dist / sl_dist) - 1.0
        if 0 <= circuity <= 2:
            records.append({
                'route_id': route_id,
                'from_stop': r0.stop_id,
                'to_stop': r1.stop_id,
                'from_parent': r0.parent_station,
                'to_parent': r1.parent_station,
                'mid_lat': (r0.stop_lat + r1.stop_lat)/2,
                'mid_lon': (r0.stop_lon + r1.stop_lon)/2,
                'circuity': circuity
            })

segs = pd.DataFrame(records)

# --- 2. Map to Poverty Data ---
print("Merging poverty data...")
h1 = pd.read_csv(DERIVED / "h1_regression_data.csv")
h1 = h1[h1['median_income'] > 0].copy() # Filter sentinels
h1['poverty_rate'] = 1 / (h1['median_income']/10000 + 1)
pov_dict = dict(zip(h1['station_id'], h1['poverty_rate']))

# If child stops have no parent_station, use the stop_id directly if it exists in h1
segs['from_pov'] = segs['from_parent'].map(pov_dict).fillna(segs['from_stop'].map(pov_dict))
segs['to_pov']   = segs['to_parent'].map(pov_dict).fillna(segs['to_stop'].map(pov_dict))

# Average poverty for the segment
segs['poverty_rate'] = segs[['from_pov', 'to_pov']].mean(axis=1)

# Drop segments without poverty data
df = segs.dropna(subset=['poverty_rate']).copy()
print(f"Segments with poverty data: {len(df)} out of {len(segs)}")

# --- 3. Statistical Tests ---
print("\n=== 1. CORRELATION ===")
corr = df['circuity'].corr(df['poverty_rate'])
from scipy.stats import pearsonr
r, p_val = pearsonr(df['circuity'], df['poverty_rate'])
print(f"Pearson r = {r:.4f}, p-value = {p_val:.4f}")

print("\n=== 2. REGRESSION (No Branch FEs) ===")
mod1 = smf.ols("circuity ~ poverty_rate", data=df).fit(cov_type="HC3")
print(mod1.summary().tables[1])
print(f"R-squared: {mod1.rsquared:.4f}")

print("\n=== 3. REGRESSION (With Branch FEs) ===")
mod2 = smf.ols("circuity ~ poverty_rate + C(route_id)", data=df).fit(cov_type="HC3")
print(mod2.summary().tables[1])
print(f"R-squared: {mod2.rsquared:.4f}")

# --- 4. Quartile Means ---
df['poverty_q'] = pd.qcut(df['poverty_rate'], q=4, labels=['Q1 (Low)', 'Q2', 'Q3', 'Q4 (High)'])
q_means = df.groupby('poverty_q')['circuity'].agg(['mean', 'sem', 'count'])
print("\n=== 4. QUARTILE MEANS ===")
print(q_means)

# --- 5. Plots ---
fig = plt.figure(figsize=(14, 5))
gs = gridspec.GridSpec(1, 2, width_ratios=[1.5, 1])

# Panel 1: Scatter
ax1 = fig.add_subplot(gs[0])
colors = {'Green-B': '#4e79a7', 'Green-C': '#59a14f', 'Green-E': '#e15759'}
for r in sorted(df['route_id'].unique()):
    subset = df[df['route_id'] == r]
    ax1.scatter(subset['poverty_rate'], subset['circuity'], label=r, color=colors.get(r, 'k'), alpha=0.7, edgecolors='w', s=60)

# Regression line
slope, intercept = np.polyfit(df['poverty_rate'], df['circuity'], 1)
x_vals = np.array([df['poverty_rate'].min(), df['poverty_rate'].max()])
ax1.plot(x_vals, slope * x_vals + intercept, color='k', linestyle='--', label=f'Trend (r={corr:.2f}, p={p_val:.3f})')
ax1.set_xlabel('Poverty Rate (1 / (median_income/10k + 1))')
ax1.set_ylabel('Segment Circuity')
ax1.set_title('Circuity vs. Poverty Rate (Segment Level)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Panel 2: Bar chart
ax2 = fig.add_subplot(gs[1])
x_pos = np.arange(len(q_means))
ax2.bar(x_pos, q_means['mean'], yerr=q_means['sem'], color='#8C7E6A', capsize=5, edgecolor='black', alpha=0.8)
ax2.set_xticks(x_pos)
ax2.set_xticklabels(q_means.index)
ax2.set_ylabel('Mean Circuity')
ax2.set_title('Mean Circuity by Poverty Quartile\n(± 1 Standard Error)')
ax2.grid(axis='y', alpha=0.3)

plt.tight_layout()
out_png = DERIVED / 'circuity_equity_plots.png'
plt.savefig(out_png, dpi=300, bbox_inches='tight')
plt.close()
print(f"\nSaved plots to {out_png}")

print("\n=== VERDICT ===")
pov_p = mod2.pvalues['poverty_rate']
pov_coef = mod2.params['poverty_rate']

if pov_coef > 0 and pov_p < 0.10:
    print("✅ VERDICT: Hypothesis supported. Higher poverty significantly predicts higher segment circuity (even controlling for branch).")
    print("The same street geometry that slows trains also disproportionately runs through lower-income neighborhoods.")
elif r > 0 and p_val < 0.10:
    print("✅ VERDICT: Hypothesis partially supported. Correlation exists across the network, though it may be absorbed by branch FEs.")
    print("The poorest branches are the most circuitous, even if segment-by-segment variation within branch is weak.")
else:
    print("❌ VERDICT: Hypothesis NOT supported. Circuity is not significantly correlated with neighborhood poverty.")
    print("The street geometry slows trains, but it does not selectively penalize low-income neighborhoods.")
    print("Pivot to the frequency equity paper.")
