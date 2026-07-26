"""
03a-merge-acs.py
================
Downloads 2022 MA Census Tract shapefiles and ACS 5-Year data using API key.
Performs spatial join with MBTA rapid transit stations.
Outputs: ma_tracts_acs.csv, stations_with_acs.csv
"""

import pandas as pd
import geopandas as gpd
import requests
from pathlib import Path
import os
import zipfile
import io
import time
from dotenv import load_dotenv

# Load env variables
load_dotenv()
CENSUS_API_KEY = os.getenv("CENSUS_API_KEY")

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data/derived/mbta_network"
DERIVED.mkdir(parents=True, exist_ok=True)
GTFS_STOPS = ROOT / "data/raw/mbta_network/gtfs/gtfs_extracted/stops.txt"
HW_VAR = DERIVED / "headway_variance.csv"

def fetch_acs_data():
    if not CENSUS_API_KEY:
        raise ValueError("CENSUS_API_KEY not found in .env")
        
    print("[03a] Fetching 2022 ACS 5-Year Data via Census API...")
    url = (
        f"https://api.census.gov/data/2022/acs/acs5?"
        f"get=NAME,B19013_001E,B03002_001E,B03002_003E,B03002_004E,B03002_012E,B08101_001E,B08101_021E"
        f"&for=tract:*&in=state:25&key={CENSUS_API_KEY}"
    )
    
    # Exponential backoff
    max_retries = 3
    for i in range(max_retries):
        r = requests.get(url)
        if r.status_code == 200:
            try:
                data = r.json()
                header = data[0]
                df = pd.DataFrame(data[1:], columns=header)
                break
            except Exception as e:
                print(f"[03a] Attempt {i+1} failed to decode JSON: {e}")
        else:
            print(f"[03a] Attempt {i+1} failed with status {r.status_code}: {r.text[:100]}")
        
        if i == max_retries - 1:
            raise RuntimeError("Failed to fetch ACS data after 3 attempts.")
        time.sleep(2 ** i)
        
    # Convert types
    numeric_cols = ["B19013_001E", "B03002_001E", "B03002_003E", "B03002_004E", "B03002_012E", "B08101_001E", "B08101_021E"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        
    df["median_income"] = df["B19013_001E"]
    
    # Avoid division by zero
    pop_valid = df["B03002_001E"].replace(0, pd.NA)
    workers_valid = df["B08101_001E"].replace(0, pd.NA)
    
    df["pct_minority"] = 100 * (1 - (df["B03002_003E"] / pop_valid))
    df["pct_transit_dependent"] = 100 * (df["B08101_021E"] / workers_valid)
    
    df["tract_fips"] = df["state"] + df["county"] + df["tract"]
    return df

def get_tiger_tracts():
    print("[03a] Downloading MA 2022 Census Tracts (TIGER)...")
    url = "https://www2.census.gov/geo/tiger/TIGER2022/TRACT/tl_2022_25_tract.zip"
    # Exponential backoff
    for i in range(3):
        r = requests.get(url)
        if r.status_code == 200:
            with zipfile.ZipFile(io.BytesIO(r.content)) as z:
                z.extractall(DERIVED / "tiger_temp")
            tracts = gpd.read_file(DERIVED / "tiger_temp" / "tl_2022_25_tract.shp")
            return tracts.to_crs("EPSG:4326")
        time.sleep(2 ** i)
    raise RuntimeError("Failed to fetch TIGER tracts.")

def main():
    acs_df = fetch_acs_data()
    acs_df.to_csv(DERIVED / "ma_tracts_acs.csv", index=False)
    
    tracts_gdf = get_tiger_tracts()
    # GEOID in TIGER matches tract_fips
    tracts_gdf = tracts_gdf.rename(columns={"GEOID": "tract_fips"})
    
    # Load stations
    stops_df = pd.read_csv(GTFS_STOPS, dtype=str)
    # Using hw_df to get the 114 parent rapid transit stations
    hw_df = pd.read_csv(HW_VAR, dtype=str)
    valid_stops = hw_df["stop_id"].unique()
    stops_filtered = stops_df[stops_df["stop_id"].isin(valid_stops)].copy()
    
    stops_filtered["lat"] = pd.to_numeric(stops_filtered["stop_lat"])
    stops_filtered["lon"] = pd.to_numeric(stops_filtered["stop_lon"])
    stops_filtered = stops_filtered.rename(columns={"stop_id": "station_id", "stop_name": "station_name"})
    
    stations_gdf = gpd.GeoDataFrame(
        stops_filtered,
        geometry=gpd.points_from_xy(stops_filtered["lon"], stops_filtered["lat"]),
        crs="EPSG:4326"
    )
    
    print("[03a] Performing spatial join (Stations -> Tracts)...")
    stations_with_tracts = gpd.sjoin(stations_gdf, tracts_gdf[["tract_fips", "geometry"]], how="left", predicate="intersects")
    
    # If point is on boundary, it might duplicate. Drop duplicates by station_id, keeping first.
    stations_with_tracts = stations_with_tracts.drop_duplicates(subset=["station_id"])
    
    stations_with_acs = stations_with_tracts.merge(acs_df[["tract_fips", "median_income", "pct_minority", "pct_transit_dependent"]], on="tract_fips", how="left")
    
    out_cols = ["station_id", "station_name", "lat", "lon", "tract_fips", "median_income", "pct_minority", "pct_transit_dependent"]
    stations_with_acs[out_cols].to_csv(DERIVED / "stations_with_acs.csv", index=False)
    
    print(f"[03a] Done. Saved {len(stations_with_acs)} stations to stations_with_acs.csv.")

if __name__ == "__main__":
    main()
