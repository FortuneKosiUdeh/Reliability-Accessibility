#!/usr/bin/env python3
"""
07-aggregate-weekly-weather.py
════════════════════════════════════════════════════════════════════════
Converts daily raw weather data into a weekly panel aggregated by
ISO year and ISO week.

Calculates:
  1. max_temp_c: Maximum temperature observed in the week.
  2. freeze_thaw_days: Count of days with TMAX > 0°C and TMIN < 0°C.

Asserts (Rule 3):
  - Weekly freeze-thaw count cannot exceed 7.
  - No null values in aggregated outputs.

Outputs:
  data/derived/boston_weather_weekly.parquet
════════════════════════════════════════════════════════════════════════
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pandas as pd

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT    = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data" / "derived"
IN_CSV  = DERIVED / "boston_weather_raw.csv"
OUT_PQ  = DERIVED / "boston_weather_weekly.parquet"

SEP = "=" * 68

def assert_or_halt(condition: bool, msg: str) -> None:
    if not condition:
        log.error("RULE 3 HALT: %s", msg)
        sys.exit(1)

def main():
    log.info(SEP)
    log.info("WEATHER AGGREGATION: DAILY TO WEEKLY")
    log.info(SEP)
    
    assert_or_halt(IN_CSV.exists(), f"Input file not found: {IN_CSV}")
    
    # Locate the header row dynamically
    skip_rows = 0
    with open(IN_CSV, 'r') as f:
        for i, line in enumerate(f):
            if line.startswith('time,'):
                skip_rows = i
                break
                
    df = pd.read_csv(IN_CSV, skiprows=skip_rows)
    df['time'] = pd.to_datetime(df['time'])
    
    # ── Feature Engineering (Daily) ────────────────────────────────────────────
    # Identify freeze-thaw days: Max temp > 0°C AND Min temp < 0°C
    df['is_freeze_thaw'] = (df['temperature_2m_max (°C)'] > 0) & (df['temperature_2m_min (°C)'] < 0)
    
    # Extract ISO year and week for panel alignment
    df['iso_year'] = df['time'].dt.isocalendar().year.astype(int)
    df['iso_week'] = df['time'].dt.isocalendar().week.astype(int)
    # Also extract month for profiling
    df['month'] = df['time'].dt.month
    
    # ── Aggregation (Weekly) ───────────────────────────────────────────────────
    weekly = df.groupby(['iso_year', 'iso_week']).agg(
        max_temp_c=('temperature_2m_max (°C)', 'max'),
        freeze_thaw_days=('is_freeze_thaw', 'sum'),
        # Keep mode of month to profile seasonal peaks
        month=('month', lambda x: x.mode()[0]) 
    ).reset_index()
    
    # ── Rule 3 Assertions ──────────────────────────────────────────────────────
    assert_or_halt(weekly['max_temp_c'].notna().all(), "Null values detected in max_temp_c")
    assert_or_halt(weekly['freeze_thaw_days'].notna().all(), "Null values detected in freeze_thaw_days")
    
    max_ft_days = weekly['freeze_thaw_days'].max()
    assert_or_halt(max_ft_days <= 7, f"Freeze-thaw days per week exceeded 7: {max_ft_days}")
    
    log.info("Weekly aggregation successful. Total weeks: %d", len(weekly))
    
    # ── Profiling Seasonal Peaks ───────────────────────────────────────────────
    print("\n" + SEP)
    print("PROFILING WEEKLY METRICS BY MONTH")
    print(SEP)
    
    # Aggregate weekly profiles up to the month level to check for alignment
    monthly_profile = weekly.groupby('month').agg(
        avg_weekly_max_temp=('max_temp_c', 'mean'),
        total_freeze_thaw_weeks=('freeze_thaw_days', lambda x: (x > 0).sum()),
        avg_freeze_thaw_days_per_week=('freeze_thaw_days', 'mean')
    ).reset_index()
    
    print(monthly_profile.round(2).to_string(index=False))
    
    # Explicitly check March and July/Aug
    print("\n--- Diagnostic Checks ---")
    march_ft = monthly_profile[monthly_profile['month'] == 3]['avg_freeze_thaw_days_per_week'].values[0]
    july_temp = monthly_profile[monthly_profile['month'] == 7]['avg_weekly_max_temp'].values[0]
    aug_temp = monthly_profile[monthly_profile['month'] == 8]['avg_weekly_max_temp'].values[0]
    
    print(f"March avg freeze-thaw days per week : {march_ft:.2f}")
    print(f"July avg weekly max temperature (°C): {july_temp:.2f}")
    print(f"August avg weekly max temp (°C)     : {aug_temp:.2f}")
    
    # ── Save Output ────────────────────────────────────────────────────────────
    # Drop month column before saving, it was just for profiling
    out_df = weekly.drop(columns=['month'])
    out_df.to_parquet(OUT_PQ, index=False)
    log.info("\nSaved weekly weather panel to: %s", OUT_PQ)

if __name__ == "__main__":
    main()
