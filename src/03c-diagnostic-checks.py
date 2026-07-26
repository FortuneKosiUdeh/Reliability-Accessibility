"""
03c-diagnostic-checks.py
========================
Generates diagnostic checks for Gap 3 (Equity Analysis):
- Summary Stats
- Visuals (Map & Scatter)
- Moran's I
- VIF
- HOLC Instrument Strength
Outputs: diagnostic_report.pdf
"""

import pandas as pd
import numpy as np
import geopandas as gpd
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.backends.backend_pdf import PdfPages
import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from libpysal.weights import KNN
from esda.moran import Moran
from pathlib import Path
import warnings

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data/derived/mbta_network"
MASTER_FILE = DERIVED / "stations_master.csv"
HW_VAR = DERIVED / "headway_variance.csv"
SCHED_DEV = DERIVED / "schedule_deviation.csv"
CENTRALITY = DERIVED / "node_centrality.csv"
OUT_PDF = DERIVED / "diagnostic_report.pdf"

# Boston City Hall
CBD_LAT, CBD_LON = 42.3601, -71.0589

def haversine(lat1, lon1, lat2, lon2):
    R = 6371.0
    phi1, phi2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2 - lat1)
    dlam = np.radians(lon2 - lon1)
    a = np.sin(dphi/2)**2 + np.cos(phi1)*np.cos(phi2)*np.sin(dlam/2)**2
    c = 2 * np.arctan2(np.sqrt(a), np.sqrt(1-a))
    return R * c

def main():
    print("[03c] Loading datasets...")
    df_master = pd.read_csv(MASTER_FILE)
    
    df_hw = pd.read_csv(HW_VAR)
    df_hw_stn = df_hw.groupby("stop_id")[["headway_variance_s2", "headway_mean_s"]].mean().reset_index()
    df_hw_stn.rename(columns={"stop_id": "station_id"}, inplace=True)
    
    try:
        df_dev = pd.read_csv(SCHED_DEV, usecols=["stop_id", "delta_t_seconds"])
        df_dev_stn = df_dev.groupby("stop_id")["delta_t_seconds"].mean().reset_index()
        df_dev_stn.rename(columns={"stop_id": "station_id"}, inplace=True)
    except Exception as e:
        print(f"[03c] WARNING: Failed to load schedule_deviation.csv. {e}")
        df_dev_stn = pd.DataFrame(columns=["station_id", "delta_t_seconds"])
        
    df_cent = pd.read_csv(CENTRALITY)
    df_cent.rename(columns={"stop_id": "station_id"}, inplace=True)
    
    # Merge
    df = df_master.merge(df_hw_stn, on="station_id", how="left")
    df = df.merge(df_dev_stn, on="station_id", how="left")
    df = df.merge(df_cent[["station_id", "betweenness_centrality"]], on="station_id", how="left")
    
    df["distance_to_cbd"] = haversine(df["lat"], df["lon"], CBD_LAT, CBD_LON)
    
    # 2.1 Coverage
    n_total = len(df)
    valid_acs = df["median_income"].notna().sum()
    valid_holc = df["holc_grade"].notna().sum()
    valid_both = df.dropna(subset=["median_income", "holc_grade"]).shape[0]
    
    # Drop rows without income or variance for modeling
    df_clean = df.dropna(subset=["median_income", "headway_variance_s2"]).copy()
    
    # HOLC Ordinal mapping (A=1, B=2, C=3, D=4)
    holc_map = {"A": 1, "B": 2, "C": 3, "D": 4}
    df_clean["holc_ordinal"] = df_clean["holc_grade"].map(holc_map)
    
    if len(df_clean) < 10:
        print("[03c] WARNING: Less than 10 valid stations found with complete ACS/Variance data.")
        f_stat = 0
        moran_i = 0
        moran_p = 1
        vif_max = 999
    else:
        # GeoDataFrame
        gdf = gpd.GeoDataFrame(
            df_clean, 
            geometry=gpd.points_from_xy(df_clean["lon"], df_clean["lat"]),
            crs="EPSG:4326"
        )
        
        # Table 1: Summary Stats
        numeric_cols = ["median_income", "headway_variance_s2", "delta_t_seconds", "holc_ordinal"]
        summ_stats = df_clean[numeric_cols].agg(['count', 'mean', 'std', 'min', 'max']).T
        
        # Moran's I
        w = KNN.from_dataframe(gdf, k=5)
        w.transform = 'R'
        moran_hw = Moran(gdf["headway_variance_s2"].fillna(0).values, w)
        moran_inc = Moran(gdf["median_income"].fillna(0).values, w)
        
        if "delta_t_seconds" in gdf.columns and gdf["delta_t_seconds"].notna().sum() > 5:
            gdf_dev = gdf.dropna(subset=["delta_t_seconds"])
            w_dev = KNN.from_dataframe(gdf_dev, k=5)
            w_dev.transform = 'R'
            moran_dev = Moran(gdf_dev["delta_t_seconds"].values, w_dev)
            m_dev_I, m_dev_p = moran_dev.I, moran_dev.p_sim
        else:
            m_dev_I, m_dev_p = np.nan, np.nan
            
        moran_res = pd.DataFrame({
            "Variable": ["Headway Variance", "Median Income", "Schedule Deviation"],
            "Moran's I": [moran_hw.I, moran_inc.I, m_dev_I],
            "p-value": [moran_hw.p_sim, moran_inc.p_sim, m_dev_p]
        })
        
        moran_i = moran_hw.I
        moran_p = moran_hw.p_sim
        
        # VIF
        df_clean["log_income"] = np.log(df_clean["median_income"].replace(0, np.nan))
        predictors = df_clean[["log_income", "pct_minority", "pct_transit_dependent", "headway_mean_s", "betweenness_centrality", "distance_to_cbd", "holc_ordinal"]].dropna()
        if len(predictors) > 5:
            X_vif = sm.add_constant(predictors)
            vif_data = pd.DataFrame()
            vif_data["Variable"] = X_vif.columns
            vif_data["VIF"] = [variance_inflation_factor(X_vif.values, i) for i in range(X_vif.shape[1])]
            vif_data = vif_data[vif_data["Variable"] != "const"]
            vif_max = vif_data["VIF"].max()
        else:
            vif_data = pd.DataFrame()
            vif_max = 999
            
        # First-stage F-statistic
        df_iv = df_clean.dropna(subset=["log_income", "holc_ordinal", "distance_to_cbd", "headway_mean_s", "betweenness_centrality"]).copy()
        if len(df_iv) > 10:
            X_iv = df_iv[["holc_ordinal", "distance_to_cbd", "headway_mean_s", "betweenness_centrality"]]
            X_iv = sm.add_constant(X_iv)
            y_iv = df_iv["log_income"]
            model_iv = sm.OLS(y_iv, X_iv).fit()
            f_stat = model_iv.fvalue
        else:
            f_stat = 0
            
        # Generate PDF
        with PdfPages(OUT_PDF) as pdf:
            # Table 1
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.axis('off')
            ax.text(0, 0.9, "Table 1: Summary Statistics", fontsize=12, weight='bold')
            ax.text(0, 0.1, summ_stats.to_string(), fontsize=10, family='monospace')
            pdf.savefig(fig)
            plt.close()
            
            # Figure 1: Map
            fig, ax = plt.subplots(figsize=(8, 8))
            gdf.plot(column="headway_variance_s2", cmap="OrRd", legend=True, ax=ax, markersize=df_clean["median_income"]/1000)
            ax.set_title("Figure 1: Stations by Headway Variance (Size ~ Income)")
            pdf.savefig(fig)
            plt.close()
            
            # Figure 2: Scatter
            fig, ax = plt.subplots(figsize=(8, 6))
            df_clean["log_hw_var"] = np.log(df_clean["headway_variance_s2"].replace(0, np.nan))
            sns.regplot(data=df_clean, x="log_income", y="log_hw_var", lowess=True, ax=ax, scatter_kws={'alpha':0.6})
            ax.set_title("Figure 2: Log(Income) vs Log(Headway Variance)")
            pdf.savefig(fig)
            plt.close()
            
            # Tables 2, 3
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.axis('off')
            ax.text(0, 0.9, "Table 2: Moran's I Spatial Autocorrelation", fontsize=12, weight='bold')
            ax.text(0, 0.75, moran_res.to_string(index=False), fontsize=10, family='monospace')
            ax.text(0, 0.5, "Table 3: Variance Inflation Factors (VIF)", fontsize=12, weight='bold')
            if not vif_data.empty:
                ax.text(0, 0.1, vif_data.to_string(index=False), fontsize=10, family='monospace')
            pdf.savefig(fig)
            plt.close()

    # 2.6 Temporal Aggregation Check
    print("[03c] Temporal Aggregation Check: var(monthly) / var(daily) = N/A (Lamp cache aggregated in step 02b)")

    # Terminal Output
    coverage_pct = (valid_both / n_total) * 100 if n_total > 0 else 0
    feasible = (coverage_pct >= 70) and (f_stat >= 10) and (vif_max <= 5)
    
    print("\n=== GAP 3 FEASIBILITY AUDIT (UPDATED WITH CORRECTED HOLC) ===")
    print(f"- Stations with ACS data: {valid_acs} / {n_total} ({(valid_acs/n_total)*100 if n_total>0 else 0:.1f}%)")
    print(f"- Stations with HOLC grade: {valid_holc} / {n_total} ({(valid_holc/n_total)*100 if n_total>0 else 0:.1f}%)")
    print(f"- HOLC instrument F-statistic: F = {f_stat:.2f}")
    print(f"- Moran's I (variance): I = {moran_i:.2f}, p = {moran_p:.4f}")
    print(f"- VIF max: {vif_max:.2f}")
    
    if feasible:
        print("- Conclusion: Feasible")
        print("- Recommendation: Proceed with Gap 3")
    else:
        print("- Conclusion: Not Feasible")
        print("- Recommendation: Pivot to Gap 1")
    
    print("- Next Step: Wait for approval.")

if __name__ == "__main__":
    main()
