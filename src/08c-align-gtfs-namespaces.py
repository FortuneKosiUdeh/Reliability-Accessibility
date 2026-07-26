#!/usr/bin/env python3
"""
08c-align-gtfs-namespaces.py
════════════════════════════════════════════════════════════════════════
Builds a robust translation crosswalk from GTFS stops.txt to map
historical parent_station restriction logs to exact child stop_id
operational segments.

Steps:
  1. Parse stops.txt for parent_station and stop_desc.
  2. Map baseline edges to their parent edges.
  3. Resolve Track_Direction (EB/WB/NB/SB) using stop_desc keywords.
  4. Aggregate 2023 historical onsets to exact edge_ids.
  5. Merge into 2024 continuous panel.
  6. Assert non-zero counts.
  7. Re-run XGBoost.
════════════════════════════════════════════════════════════════════════
"""
import logging
import sys
import glob
from pathlib import Path
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw" / "Speed_Restrictions_by_Day"
STOPS_TXT = ROOT / "data" / "raw" / "gtfs" / "gtfs_extracted" / "stops.txt"
PANEL_PQ = ROOT / "data" / "derived" / "exploratory_baseline_panel_2024.parquet"
OUT_PQ = ROOT / "data" / "derived" / "historical_sr_features_aligned.parquet"

SEP = "=" * 68

def assert_or_halt(condition: bool, msg: str) -> None:
    if not condition:
        log.error("RULE 3 HALT: %s", msg)
        sys.exit(1)

def build_crosswalk(edges_df, stops_df):
    """Maps parent_edge + direction to exact baseline edge_id"""
    # Create lookups
    stop_to_parent = dict(zip(stops_df['stop_id'].astype(str), stops_df['parent_station'].astype(str)))
    stop_to_desc = dict(zip(stops_df['stop_id'].astype(str), stops_df['stop_desc'].astype(str).str.lower()))
    
    # Map edges to parents
    crosswalk = []
    for _, row in edges_df.iterrows():
        eid = row['edge_id']
        parts = eid.split('→')
        if len(parts) == 2:
            f_stop, t_stop = parts
            p_from = stop_to_parent.get(f_stop, f_stop)
            p_to = stop_to_parent.get(t_stop, t_stop)
            
            # Handle nan strings
            if p_from == 'nan' or not p_from: p_from = f_stop
            if p_to == 'nan' or not p_to: p_to = t_stop
                
            parent_edge = f"{p_from} | {p_to}"
            
            # Determine direction from stop_desc
            desc = stop_to_desc.get(f_stop, "")
            
            is_eb_nb = any(k in desc for k in ['east', 'north', 'inbound'])
            is_wb_sb = any(k in desc for k in ['west', 'south', 'outbound'])
            
            direction_group = None
            if is_eb_nb and not is_wb_sb:
                direction_group = 'EB_NB'
            elif is_wb_sb and not is_eb_nb:
                direction_group = 'WB_SB'
            
            crosswalk.append({
                'edge_id': eid,
                'parent_edge': parent_edge,
                'single_parent': p_from,
                'direction_group': direction_group
            })
            
    return pd.DataFrame(crosswalk)

def main():
    log.info(SEP)
    log.info("1. NAMESPACE ALIGNMENT: PARENT STATIONS TO CHILD SEGMENTS")
    log.info(SEP)
    
    # 1. Load Data
    stops = pd.read_csv(STOPS_TXT)
    panel = pd.read_parquet(PANEL_PQ)
    
    # Extract unique edges from panel
    edges_df = panel[['edge_id']].drop_duplicates()
    cw_df = build_crosswalk(edges_df, stops)
    
    # 2. Process Historical Backlog with Directional Resolution
    csv_files = glob.glob(str(RAW_DIR / "2023-*.csv"))
    df_list = [pd.read_csv(f, parse_dates=['Calendar_Date', 'Date_Restriction_Reported']) for f in csv_files]
    hist = pd.concat(df_list, ignore_index=True)
    
    hist = hist[hist['Restriction_Reason'].isin(['Track', 'Structural'])].copy()
    hist = hist.sort_values(by=['ID', 'Calendar_Date', 'Restriction_Path'])
    hist = hist.drop_duplicates(subset=['ID', 'Calendar_Date'], keep='first')
    onsets = hist.sort_values(by=['ID', 'Calendar_Date']).groupby('ID').first().reset_index()
    
    # Resolve exact edge_id
    exact_edges = []
    for _, row in onsets.iterrows():
        loc = str(row['Loc_GTFS_Stop_ID'])
        tr_dir = str(row['Track_Direction']).upper()
        
        # Determine direction group
        if tr_dir in ['EB', 'NB']:
            d_group = 'EB_NB'
        elif tr_dir in ['WB', 'SB']:
            d_group = 'WB_SB'
        else:
            d_group = None
            
        # Try to match
        match = cw_df[(cw_df['parent_edge'] == loc) & (cw_df['direction_group'] == d_group)]
        if len(match) == 1:
            exact_edges.append(match['edge_id'].values[0])
        elif len(match) > 1:
            exact_edges.append(match['edge_id'].values[0]) # Fallback
        else:
            # Try without direction
            match_no_dir = cw_df[cw_df['parent_edge'] == loc]
            if len(match_no_dir) > 0:
                exact_edges.append(match_no_dir['edge_id'].values[0])
            else:
                # Try single station fallback
                match_single = cw_df[cw_df['single_parent'] == loc]
                if len(match_single) > 0:
                    exact_edges.append(match_single['edge_id'].values[0])
                else:
                    exact_edges.append(None)
                    
    onsets['exact_edge_id'] = exact_edges
    
    # Aggregate
    aligned_hist = onsets.dropna(subset=['exact_edge_id']).groupby('exact_edge_id').size().reset_index(name='historical_onset_count_2023')
    aligned_hist.rename(columns={'exact_edge_id': 'edge_id'}, inplace=True)
    aligned_hist.to_parquet(OUT_PQ, index=False)
    
    log.info(f"Successfully mapped {aligned_hist['historical_onset_count_2023'].sum()} historical onsets to precise baseline edges.")
    
    # 3. Merge into Panel
    panel_merged = panel.merge(aligned_hist, on='edge_id', how='left')
    panel_merged['historical_onset_count_2023'] = panel_merged['historical_onset_count_2023'].fillna(0).astype(int)
    
    # INLINE ASSERTION (Rule 3)
    total_historical = panel_merged['historical_onset_count_2023'].sum()
    assert_or_halt(total_historical > 0, "Namespace alignment failed: historical feature is uniformly zero.")
    
    log.info(f"Join successful. Panel now contains {total_historical} total historical onset events.")
    
    # 4. Re-run XGBoost
    log.info("\n" + SEP)
    log.info("2. RE-EVALUATING XGBOOST PREDICTIVE LIFT")
    log.info(SEP)
    
    # Re-create features
    df = panel_merged.sort_values(by=['edge_id', 'iso_week']).reset_index(drop=True)
    df['rolling_4wk_onsets'] = df.groupby('edge_id')['is_new_sr_onset'].transform(
        lambda x: x.shift(1).rolling(window=4, min_periods=1).sum().fillna(0)
    )
    df['line'] = df['route_id'].apply(lambda x: 'Green' if 'Green' in str(x) else str(x))
    line_dummies = pd.get_dummies(df['line'], prefix='line', drop_first=True, dtype=int)
    
    df['is_landfill'] = (df['substrate_class'] == 'Landfill').astype(int)
    df['is_glacial_till'] = (df['substrate_class'] == 'Glacial_Till').astype(int)
    df['landfill_x_maxtemp'] = df['is_landfill'] * df['max_temp_c']
    df['till_x_freezethaw'] = df['is_glacial_till'] * df['freeze_thaw_days']
    
    feature_cols = [
        'max_temp_c', 
        'freeze_thaw_days',
        'landfill_x_maxtemp',
        'till_x_freezethaw',
        'rolling_4wk_onsets',
        'historical_onset_count_2023'
    ] + list(line_dummies.columns)
    
    model_df = pd.concat([df[['iso_week', 'is_new_sr_onset'] + feature_cols[:6]], line_dummies], axis=1)
    
    train_mask = model_df['iso_week'] <= 35
    test_mask = model_df['iso_week'] > 35
    
    X_train = model_df.loc[train_mask, feature_cols]
    y_train = model_df.loc[train_mask, 'is_new_sr_onset']
    X_test = model_df.loc[test_mask, feature_cols]
    y_test = model_df.loc[test_mask, 'is_new_sr_onset']
    
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos = n_neg / n_pos if n_pos > 0 else 1
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=100, max_depth=3, learning_rate=0.05,
        scale_pos_weight=scale_pos, eval_metric="aucpr",
        random_state=42, use_label_encoder=False
    )
    
    xgb_model.fit(X_train, y_train)
    y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
    
    pr_auc = average_precision_score(y_test, y_pred_proba)
    top_5_idx = np.argsort(y_pred_proba)[-5:]
    top_5_actuals = y_test.iloc[top_5_idx].values
    top_5_precision = np.mean(top_5_actuals)
    
    print("\n" + SEP)
    print("UPDATED XGBOOST PREDICTIVE MODEL RESULTS")
    print(SEP)
    print(f"PR-AUC Score:      {pr_auc:.4f}")
    print(f"Top-5 Precision:   {top_5_precision:.4f}  ({int(top_5_actuals.sum())}/5 correctly predicted)")
    print("-" * 68)
    
    importances = xgb_model.feature_importances_
    feat_imp = pd.DataFrame({'Feature': feature_cols, 'Importance (Gain)': importances})
    feat_imp = feat_imp.sort_values('Importance (Gain)', ascending=False)
    
    print("REVISED FEATURE IMPORTANCE RANKINGS:")
    for idx, row in feat_imp.iterrows():
        bar_len = int(row['Importance (Gain)'] * 50)
        bar = '█' * bar_len
        print(f"{row['Feature']:>30} | {row['Importance (Gain)']:>6.4f} | {bar}")
    print(SEP)

if __name__ == "__main__":
    main()
