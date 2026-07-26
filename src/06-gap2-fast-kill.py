"""
06-gap2-fast-kill.py
====================
Gap 2 - Causal Propagation Fast-Kill Tests.
"""

import pandas as pd
import numpy as np
import duckdb
from pathlib import Path
import statsmodels.api as sm
import statsmodels.formula.api as smf
import warnings

warnings.filterwarnings('ignore')

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data/derived/mbta_network"

LAMP_PATHS = [
    ROOT / "data/raw/mbta_network/lamp_cache.parquet",
    ROOT / "data/lamp_cache.parquet"
]
LAMP_CACHE = next((p for p in LAMP_PATHS if p.exists()), None)
WEATHER_FILE = DERIVED / "weather/daily_weather_processed.csv"

def get_station_pairs():
    q = f"""
    SELECT 
        previous_parent_station AS upstream, 
        parent_station AS downstream, 
        MODE(route_id) AS primary_route,
        COUNT(*) AS obs
    FROM parquet_scan('{LAMP_CACHE}')
    WHERE YEAR(service_date) = 2024
      AND previous_parent_station IS NOT NULL
      AND parent_station IS NOT NULL
    GROUP BY 1, 2
    HAVING COUNT(*) > 1000
    """
    df = duckdb.query(q).df()
    df["line"] = df["primary_route"].str.split("-").str[0]
    return df

def get_station_window_variance():
    q = f"""
    SELECT 
        parent_station AS station_id,
        CAST(service_date AS DATE) AS date,
        FLOOR(stop_departure_sec / 900) AS time_window_id,
        VAR_SAMP(headway_trunk_seconds) AS headway_variance,
        MEDIAN(headway_trunk_seconds) AS scheduled_headway,
        MODE(route_id) AS primary_route
    FROM parquet_scan('{LAMP_CACHE}')
    WHERE YEAR(service_date) = 2024
      AND isodow(service_date) BETWEEN 1 AND 5
      AND (FLOOR(stop_departure_sec / 900) BETWEEN 24 AND 39 OR FLOOR(stop_departure_sec / 900) BETWEEN 64 AND 75)
    GROUP BY 1, 2, 3
    """
    df = duckdb.query(q).df()
    df["date"] = pd.to_datetime(df["date"])
    df["month"] = df["date"].dt.month
    return df

def main():
    print("=== BUILDING STATION-PAIR PANEL FOR FAST-KILL TESTS ===")
    pairs = get_station_pairs()
    stn_var = get_station_window_variance()
    
    # Merge upstream
    up_df = pairs.merge(stn_var, left_on="upstream", right_on="station_id")
    up_df = up_df.rename(columns={
        "headway_variance": "sigma2_up",
        "scheduled_headway": "sched_headway_up"
    })
    
    # Merge downstream (at t+1, t+2, t+3)
    down_df = stn_var.copy()
    down_df = down_df.rename(columns={
        "headway_variance": "sigma2_down",
        "scheduled_headway": "sched_headway_down"
    })
    
    # Base panel is (upstream_station, downstream_station, date, time_window_id)
    panel = up_df.copy()
    
    # Lag 1
    d1 = down_df.copy()
    d1["time_window_id"] = d1["time_window_id"] - 1 # to match with up_df's t
    panel = panel.merge(d1[["station_id", "date", "time_window_id", "sigma2_down", "sched_headway_down"]],
                        left_on=["downstream", "date", "time_window_id"],
                        right_on=["station_id", "date", "time_window_id"],
                        how="inner", suffixes=("", "_lag1"))
    panel = panel.rename(columns={"sigma2_down": "sigma2_down_lag1"})
    
    # Lag 2
    d2 = down_df.copy()
    d2["time_window_id"] = d2["time_window_id"] - 2
    panel = panel.merge(d2[["station_id", "date", "time_window_id", "sigma2_down"]],
                        left_on=["downstream", "date", "time_window_id"],
                        right_on=["station_id", "date", "time_window_id"],
                        how="inner")
    panel = panel.rename(columns={"sigma2_down": "sigma2_down_lag2"})
    
    # Lag 3
    d3 = down_df.copy()
    d3["time_window_id"] = d3["time_window_id"] - 3
    panel = panel.merge(d3[["station_id", "date", "time_window_id", "sigma2_down"]],
                        left_on=["downstream", "date", "time_window_id"],
                        right_on=["station_id", "date", "time_window_id"],
                        how="inner")
    panel = panel.rename(columns={"sigma2_down": "sigma2_down_lag3"})
    
    # Merge weather
    weather = pd.read_csv(WEATHER_FILE)
    weather["date"] = pd.to_datetime(weather["date"])
    panel = panel.merge(weather[["date", "rain_high_90", "wind_high_90"]], on="date", how="inner")
    panel["rain_high"] = panel["rain_high_90"]
    panel["wind_high"] = panel["wind_high_90"]
    
    # Clean up panel
    panel = panel.dropna(subset=["sigma2_up", "sigma2_down_lag1", "sigma2_down_lag2", "sigma2_down_lag3"])
    
    # Convert month_str for categorical
    panel["month_str"] = panel["month"].astype(str)
    panel["time_str"] = panel["time_window_id"].astype(str)
    
    print("\n=== FAST KILL TEST 1: PROPAGATION CORRELATION ===")
    panel["pair_id"] = panel["upstream"] + "_" + panel["downstream"]
    n_pairs = panel["pair_id"].nunique()
    
    corrs = panel.groupby("pair_id")[["sigma2_up", "sigma2_down_lag1", "sigma2_down_lag2", "sigma2_down_lag3"]].corr()
    
    c1 = corrs.xs("sigma2_up", level=1)["sigma2_down_lag1"].dropna()
    c2 = corrs.xs("sigma2_up", level=1)["sigma2_down_lag2"].dropna()
    c3 = corrs.xs("sigma2_up", level=1)["sigma2_down_lag3"].dropna()
    
    m_c1, m_c2, m_c3 = c1.median(), c2.median(), c3.median()
    ci_lower = c1.quantile(0.025)
    ci_upper = c1.quantile(0.975)
    
    print(f"- Number of station pairs: {n_pairs}")
    print(f"- Median correlation (lag 1): {m_c1:.4f} [95% CI: {ci_lower:.4f}, {ci_upper:.4f}]")
    print(f"- Median correlation (lag 2): {m_c2:.4f}")
    print(f"- Median correlation (lag 3): {m_c3:.4f}")
    
    if m_c1 >= 0.2 or m_c2 >= 0.2 or m_c3 >= 0.2:
        status1 = "PASS"
    else:
        status1 = "FAIL"
    print(f"- Status: {status1}")
    
    print("\n=== FAST KILL TEST 2: INSTRUMENT RELEVANCE ===")
    mod_iv = smf.ols("sigma2_up ~ rain_high + wind_high + sched_headway_up + C(time_str) + C(line) + C(month_str)", data=panel)
    res_iv = mod_iv.fit(cov_type='cluster', cov_kwds={'groups': panel['pair_id']})
    
    # F-test for rain_high=0 and wind_high=0
    f_test = res_iv.wald_test("rain_high = 0, wind_high = 0")
    f_stat = float(np.squeeze(f_test.statistic))
    
    # Partial R2 is complicated with clustered SEs, we'll just report F
    print(f"- Instruments: rain_high, wind_high")
    print(f"- First-stage F-statistic: {f_stat:.2f}")
    status2 = "PASS" if f_stat >= 10 else "FAIL"
    print(f"- Status: {status2}")
    
    print("\n=== FAST KILL TEST 3: EXCLUSION RESTRICTION (PLACEBO) ===")
    if status2 == "PASS":
        # Regress future upstream variance (at t+1) on today's weather
        # Need upstream variance at t+1
        up_future = stn_var.copy()
        up_future["time_window_id"] = up_future["time_window_id"] - 1
        panel2 = panel.merge(up_future[["station_id", "date", "time_window_id", "headway_variance"]],
                             left_on=["upstream", "date", "time_window_id"],
                             right_on=["station_id", "date", "time_window_id"], how="inner")
        
        mod_plac = smf.ols("headway_variance ~ rain_high + wind_high + sched_headway_up + C(time_str) + C(line) + C(month_str)", data=panel2)
        res_plac = mod_plac.fit(cov_type='cluster', cov_kwds={'groups': panel2['pair_id']})
        f_plac = float(np.squeeze(res_plac.wald_test("rain_high = 0, wind_high = 0").statistic))
        
        print(f"- Placebo F-statistic: {f_plac:.2f}")
        status3 = "PASS" if f_plac <= 5 else "FAIL"
        print(f"- Status: {status3}")
    else:
        print("- Skipped due to Test 2 Failure")
        status3 = "FAIL"
        
    print("\n=== GAP 2 FAST KILL ===")
    print(f"- Test 1: {status1}")
    print(f"- Test 2: {status2}")
    print(f"- Test 3: {status3}")
    
    if status1 == "PASS" and status2 == "PASS" and status3 == "PASS":
        print("- Conclusion: Feasible")
        print("- Recommendation: Proceed with Gap 2")
    else:
        print("- Conclusion: Not Feasible")
        print("- Recommendation: Pivot to alternative / Stop research")

if __name__ == "__main__":
    main()
