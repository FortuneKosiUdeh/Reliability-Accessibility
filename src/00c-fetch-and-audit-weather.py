#!/usr/bin/env python3
import urllib.request
import pandas as pd
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data" / "derived"
OUT_CSV = DERIVED / "boston_weather_raw.csv"

DERIVED.mkdir(parents=True, exist_ok=True)

# 1. Download using Open-Meteo Historical API for Boston Logan (KBOS: 42.3645, -71.0028)
# We request daily max temp, min temp, and precipitation from 2020-01-01 to 2024-12-31
url = (
    "https://archive-api.open-meteo.com/v1/archive?"
    "latitude=42.3645&longitude=-71.0028&"
    "start_date=2020-01-01&end_date=2024-12-31&"
    "daily=temperature_2m_max,temperature_2m_min,precipitation_sum&"
    "timezone=America/New_York&format=csv"
)

print(f"Downloading historical weather data to {OUT_CSV} ...")
try:
    urllib.request.urlretrieve(url, OUT_CSV)
    print("Download complete.\n")
except Exception as e:
    print(f"Failed to download: {e}")
    sys.exit(1)

# 2. Audit
print("="*60)
print("WEATHER DATASET AUDIT PROFILE")
print("="*60)

# Open-Meteo CSV format includes a few lines of metadata at the top.
# We find the header row dynamically.
skip_rows = 0
with open(OUT_CSV, 'r') as f:
    for i, line in enumerate(f):
        if line.startswith('time,'):
            skip_rows = i
            break

df = pd.read_csv(OUT_CSV, skiprows=skip_rows)
df['time'] = pd.to_datetime(df['time'])

# Sort chronologically just in case
df = df.sort_values('time').reset_index(drop=True)

# Basic shape and dates
start_date = df['time'].min()
end_date = df['time'].max()
total_rows = len(df)

print(f"Total rows: {total_rows}")
print(f"Start date: {start_date.strftime('%Y-%m-%d')}")
print(f"End date:   {end_date.strftime('%Y-%m-%d')}")

# Check for missing dates in the time series
expected_dates = pd.date_range(start=start_date, end=end_date, freq='D')
missing_dates = expected_dates.difference(df['time'])
expected_count = len(expected_dates)

print(f"Expected days in range: {expected_count}")
print(f"Actual days in dataset: {total_rows}")
if len(missing_dates) > 0:
    print(f"WARNING: Missing {len(missing_dates)} dates in the sequence!")
    print("Missing dates sample:", missing_dates[:5].tolist())
else:
    print("Time series continuity: PERFECT (no missing dates)")

print("\n--- Missing Value Ratios ---")
# Open-Meteo columns: time, temperature_2m_max (°C), temperature_2m_min (°C), precipitation (mm)
for col in df.columns:
    if col == 'time':
        continue
    missing_count = df[col].isna().sum()
    missing_pct = (missing_count / total_rows) * 100
    print(f"{col:25s}: {missing_count:4d} missing ({missing_pct:5.2f}%)")

print("="*60)
