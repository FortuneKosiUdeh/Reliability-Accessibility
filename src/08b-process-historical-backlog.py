#!/usr/bin/env python3
"""
08b-process-historical-backlog.py
════════════════════════════════════════════════════════════════════════
Processes raw 2023 historical speed restriction backlog to generate
a clean segment-level baseline of historical loads.

Handles structural issues:
  1. Multi-Segment Duplication (collapse by ID and Date)
  2. Onset vs. Duration (filter to first onset date per ID)
  3. Reason Confounding (isolate 'Track' and 'Structural' only)
════════════════════════════════════════════════════════════════════════
"""
import logging
import sys
from pathlib import Path
import glob
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "Speed_Restrictions_by_Day"
OUT_PQ = ROOT / "data" / "derived" / "historical_sr_features.parquet"

SEP = "=" * 68

def main():
    log.info(SEP)
    log.info("PROCESSING 2023 HISTORICAL SPEED RESTRICTION BACKLOG")
    log.info(SEP)
    
    if not RAW_DIR.exists():
        log.error(f"Raw directory not found: {RAW_DIR}")
        sys.exit(1)
        
    # 1. Load all 2023 CSVs
    csv_files = glob.glob(str(RAW_DIR / "2023-*.csv"))
    if not csv_files:
        log.error("No 2023 CSV files found.")
        sys.exit(1)
        
    df_list = []
    for f in csv_files:
        # Load with minimal columns to save memory if necessary, but we'll load all
        df = pd.read_csv(f, parse_dates=['Calendar_Date', 'Date_Restriction_Reported'])
        df_list.append(df)
        
    full_df = pd.concat(df_list, ignore_index=True)
    log.info(f"Loaded {len(csv_files)} files. Total raw rows: {len(full_df):,}")
    
    # 2. Structural Fix 3: Confounding Restriction Reasons
    # Only keep 'Track' and 'Structural'
    valid_reasons = ['Track', 'Structural']
    df_clean = full_df[full_df['Restriction_Reason'].isin(valid_reasons)].copy()
    log.info(f"Rows after filtering to Track/Structural: {len(df_clean):,}")
    
    # 3. Structural Fix 1: Multi-Segment Duplication
    # Sort to ensure deterministic dropping (e.g., keeping 'Start' segment if possible)
    df_clean = df_clean.sort_values(by=['ID', 'Calendar_Date', 'Restriction_Path'])
    df_clean = df_clean.drop_duplicates(subset=['ID', 'Calendar_Date'], keep='first')
    log.info(f"Rows after dropping multi-segment duplicates: {len(df_clean):,}")
    
    # 4. Structural Fix 2: Onset vs Duration
    # Keep only the very first calendar date observed for each restriction ID in 2023
    df_clean = df_clean.sort_values(by=['ID', 'Calendar_Date'])
    onsets = df_clean.groupby('ID').first().reset_index()
    log.info(f"Total unique historical onsets isolated for 2023: {len(onsets):,}")
    
    # 5. Map to Edge ID
    # Convert 'place-armnl | place-boyls' to 'place-armnl→place-boyls'
    onsets['edge_id'] = onsets['Loc_GTFS_Stop_ID'].astype(str).str.replace(' | ', '→', regex=False)
    
    # 6. Aggregate Baseline to Track Segment
    historical_baseline = onsets.groupby('edge_id').size().reset_index(name='historical_onset_count_2023')
    
    # 7. Save and Report
    historical_baseline.to_parquet(OUT_PQ, index=False)
    
    print("\n" + SEP)
    print("HISTORICAL BASELINE PROFILE (2023)")
    print(SEP)
    print(f"Total unique network segments with historical onsets: {len(historical_baseline)}")
    print(f"Total historical onsets mapped: {historical_baseline['historical_onset_count_2023'].sum()}")
    print("-" * 68)
    print("DISTRIBUTION OF 2023 ONSET COUNTS PER SEGMENT:")
    dist = historical_baseline['historical_onset_count_2023'].value_counts().sort_index()
    for count, segs in dist.items():
        print(f"Segments with {count} onset(s): {segs}")
    print(SEP)
    print(f"Baseline saved to: {OUT_PQ}")

if __name__ == "__main__":
    main()
