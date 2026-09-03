"""
26-d-branch-comparison.py
=========================
Natural experiment: D Branch (grade-separated) vs. surface branches (B/C/E).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy import stats
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

GTFS    = 'data/raw/gtfs/gtfs_extracted'
OUT_DIR = Path('model_revisions_20260726')
OUT_DIR.mkdir(exist_ok=True)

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

def stop_cum_dist(stop_lat, stop_lon, sh_c):
    dists = haversine_m(stop_lat, stop_lon,
                        sh_c['shape_pt_lat'].values, sh_c['shape_pt_lon'].values)
    return sh_c['cum_dist_m'].iloc[np.argmin(dists)]

def parse_t(t):
    if pd.isna(t): return np.nan
    p = t.split(':')
    return int(p[0])*3600 + int(p[1])*60 + int(p[2])

def process_route(route_id, route_short, trips_all, stop_times, shapes, stops):
    """Compute segment metrics for one route. Returns DataFrame of segments."""
    gl = trips_all[trips_all['route_id'] == route_id][['route_id','trip_id','shape_id']].drop_duplicates()
    if gl.empty:
        print(f"  No trips found for {route_id}")
        return pd.DataFrame()
    
    shape_sizes = shapes.groupby('shape_id').size().reset_index(name='n_pts')
    gl = gl.merge(shape_sizes, on='shape_id')
    rep = gl.sort_values('n_pts', ascending=False).groupby('route_id').first().reset_index()
    
    records = []
    for _, row in rep.iterrows():
        trip_id, shape_id = row['trip_id'], row['shape_id']
        sh = shapes[shapes['shape_id'] == shape_id].sort_values('shape_pt_sequence').reset_index(drop=True)
        if len(sh) < 2: continue
        sh = build_shape_cum_dist(sh)

        st = stop_times[stop_times['trip_id'] == trip_id].copy()
        st = st.merge(stops[['stop_id','stop_lat','stop_lon']], on='stop_id', how='left')
        st = st.sort_values('stop_sequence').reset_index(drop=True)
        st['arr_s'] = st['arrival_time'].apply(parse_t)
        st['dep_s'] = st['departure_time'].apply(parse_t)
        try:
            st['cum_dist_m'] = st.apply(lambda r: stop_cum_dist(r.stop_lat, r.stop_lon, sh), axis=1)
        except Exception as e:
            print(f"  Shape mapping error: {e}")
            continue

        for i in range(len(st) - 1):
            r0, r1 = st.iloc[i], st.iloc[i+1]
            sl_dist    = haversine_m(r0.stop_lat, r0.stop_lon, r1.stop_lat, r1.stop_lon)
            route_dist = abs(r1.cum_dist_m - r0.cum_dist_m)
            travel_t   = r1.arr_s - r0.dep_s

            if pd.isna(travel_t) or travel_t < 10 or travel_t > 600: continue
            if sl_dist < 10 or route_dist < 10: continue

            circuity  = (route_dist / sl_dist) - 1.0
            speed_mph = (route_dist / travel_t) * 2.23694

            if 0 <= circuity <= 2 and 2 < speed_mph < 35:
                records.append({
                    'branch':           route_short,
                    'branch_type':      'Grade-Separated (D)' if route_short == 'D' else 'Surface (B/C/E)',
                    'route_dist_m':     route_dist,
                    'sl_dist_m':        sl_dist,
                    'circuity_ratio':   round(circuity, 4),
                    'speed_mph':        round(speed_mph, 3),
                    'segment_length_km': round(route_dist / 1000, 4),
                    'stops_per_km':     round(1000 / route_dist, 4),
                })
    return pd.DataFrame(records)

# ── Load GTFS ─────────────────────────────────────────────────────────────────
print("Loading GTFS...")
trips      = pd.read_csv(f'{GTFS}/trips.txt',      low_memory=False)
stop_times = pd.read_csv(f'{GTFS}/stop_times.txt', low_memory=False)
shapes     = pd.read_csv(f'{GTFS}/shapes.txt')
stops      = pd.read_csv(f'{GTFS}/stops.txt')

# ── Process all four branches ──────────────────────────────────────────────────
ALL_ROUTES = {'Green-D': 'D', 'Green-B': 'B', 'Green-C': 'C', 'Green-E': 'E'}
frames = []
for route_id, short in ALL_ROUTES.items():
    print(f"Processing {route_id}...")
    df_r = process_route(route_id, short, trips, stop_times, shapes, stops)
    print(f"  → {len(df_r)} segments")
    frames.append(df_r)

df = pd.concat(frames, ignore_index=True)
print(f"\nTotal segments: {len(df)}")

# ── TASK 1: D Branch Descriptive Stats ────────────────────────────────────────
d_segs  = df[df['branch'] == 'D']
bc_segs = df[df['branch'].isin(['B','C','E'])]

print("\n=== TASK 1: D BRANCH DESCRIPTIVE STATS ===")
for col in ['circuity_ratio','speed_mph','segment_length_km','stops_per_km']:
    print(f"  {col}: mean={d_segs[col].mean():.3f}, std={d_segs[col].std():.3f}, "
          f"min={d_segs[col].min():.3f}, max={d_segs[col].max():.3f}")

# ── TASK 2: Comparison Table + t-tests ────────────────────────────────────────
print("\n=== TASK 2: COMPARISON TABLE ===")
def row_stats(label, grp):
    return {
        'Branch Type': label,
        'N':           len(grp),
        'Mean Circuity':         round(grp['circuity_ratio'].mean(), 4),
        'Mean Speed (mph)':      round(grp['speed_mph'].mean(), 2),
        'Mean Seg Length (km)':  round(grp['segment_length_km'].mean(), 3),
        'Mean Stops/km':         round(grp['stops_per_km'].mean(), 3),
    }

comp = pd.DataFrame([
    row_stats('Grade-Separated (D)', d_segs),
    row_stats('Surface (B/C/E)',      bc_segs),
])
print(comp.to_string(index=False))

# Welch's t-tests
t_speed, p_speed  = stats.ttest_ind(d_segs['speed_mph'],    bc_segs['speed_mph'],    equal_var=False)
t_circ,  p_circ   = stats.ttest_ind(d_segs['circuity_ratio'], bc_segs['circuity_ratio'], equal_var=False)

print(f"\nWelch t-test — Speed:    t={t_speed:.3f}, p={p_speed:.4f}")
print(f"Welch t-test — Circuity: t={t_circ:.3f},  p={p_circ:.4f}")

# ── TASK 3: Violin Plot ────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(11, 5))
palette   = {'Grade-Separated (D)': '#2196F3', 'Surface (B/C/E)': '#FF7043'}

for ax, col, ylabel, title in zip(
        axes,
        ['speed_mph', 'circuity_ratio'],
        ['Scheduled Speed (mph)', 'Circuity Ratio'],
        ['Operating Speed by Branch Type', 'Route Circuity by Branch Type']):
    
    groups     = df['branch_type'].unique()
    data_parts = [df[df['branch_type'] == g][col].values for g in ['Grade-Separated (D)', 'Surface (B/C/E)']]
    labels     = ['Grade-Sep. (D)', 'Surface (B/C/E)']
    colors     = ['#2196F3', '#FF7043']
    
    vp = ax.violinplot(data_parts, positions=[1, 2], showmedians=True, showextrema=True)
    for patch, color in zip(vp['bodies'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)
    vp['cmedians'].set_color('white')
    vp['cmedians'].set_linewidth(2)
    for part in ['cbars','cmins','cmaxes']:
        vp[part].set_color('gray')
    
    ax.set_xticks([1, 2])
    ax.set_xticklabels(labels)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis='y', alpha=0.3)

fig.suptitle('MBTA Green Line: Natural Experiment\nGrade-Separated (D Branch) vs. Surface Branches (B, C, E)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
plt.savefig(OUT_DIR / 'd_branch_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"\nSaved figure to {OUT_DIR / 'd_branch_comparison.png'}")

# ── TASK 4: Interpretation ────────────────────────────────────────────────────
d_circ  = d_segs['circuity_ratio'].mean()
bc_circ = bc_segs['circuity_ratio'].mean()
d_sp    = d_segs['speed_mph'].mean()
bc_sp   = bc_segs['speed_mph'].mean()

pct_lower_circ = (bc_circ - d_circ) / bc_circ * 100
pct_higher_sp  = (d_sp - bc_sp)    / bc_sp    * 100

sig_speed  = "statistically significant" if p_speed  < 0.05 else "NOT statistically significant"
sig_circ   = "statistically significant" if p_circ   < 0.05 else "NOT statistically significant"

print("\n=== TASK 4: INTERPRETATION ===")
print(f"The D Branch has {pct_lower_circ:.1f}% lower circuity ({d_circ:.3f} vs. {bc_circ:.3f}) — {sig_circ} (p={p_circ:.4f}).")
print(f"The D Branch operates {pct_higher_sp:.1f}% faster ({d_sp:.2f} mph vs. {bc_sp:.2f} mph) — {sig_speed} (p={p_speed:.4f}).")
print("\nCaveats:")
print("  - D Branch has fewer stops, longer inter-stop spacing, and different land use context.")
print("  - D Branch mixes surface operation (Riverside to Newton Highlands) with reserved ROW — not purely grade-separated.")
print("  - The natural experiment strengthens the circuity narrative qualitatively but should not be over-claimed causally.")

comp.to_csv(OUT_DIR / 'd_branch_comparison_table.csv', index=False)
print(f"\nTable saved to {OUT_DIR / 'd_branch_comparison_table.csv'}")
