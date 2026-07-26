"""
03b-merge-holc.py
=================
Loads the manual HOLC CSV and merges it with the existing ACS station data based on Census Tract.
Outputs: stations_with_holc.csv, stations_master.csv
"""

import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data/derived/mbta_network"
ACS_STATIONS = DERIVED / "stations_with_acs.csv"
OUT_FILE = DERIVED / "stations_with_holc.csv"
MASTER_FILE = DERIVED / "stations_master.csv"
HOLC_CSV = ROOT / "data/dataverse_files/Boston_Tracts_2010_HOLC.csv"

def main():
    print("[03b] Loading stations with ACS data...")
    stations_df = pd.read_csv(ACS_STATIONS, dtype={"tract_fips": str})
    
    print("[03b] Loading manual HOLC CSV data...")
    holc_df = pd.read_csv(HOLC_CSV, dtype={"CT_ID_10": str})
    
    # Merge based on tract
    print("[03b] Merging on Tract FIPS...")
    stations_with_holc = stations_df.merge(
        holc_df, left_on="tract_fips", right_on="CT_ID_10", how="left"
    )
    
    stations_with_holc.rename(columns={"Grade": "holc_grade"}, inplace=True)
    
    # Save standalone HOLC output
    out_cols = ["station_id", "holc_grade", "redline"]
    stations_with_holc[out_cols].to_csv(OUT_FILE, index=False)
    
    # Save master file (already merged)
    stations_with_holc.drop(columns=["CT_ID_10"], inplace=True)
    stations_with_holc.to_csv(MASTER_FILE, index=False)
    
    valid_holc = stations_with_holc["holc_grade"].notna().sum()
    print(f"[03b] Created {OUT_FILE} and {MASTER_FILE}")
    print(f"[03b] {valid_holc}/{len(stations_with_holc)} stations matched with HOLC grade.")

if __name__ == "__main__":
    main()
