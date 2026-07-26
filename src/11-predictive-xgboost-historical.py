#!/usr/bin/env python3
"""
11-predictive-xgboost-historical.py
════════════════════════════════════════════════════════════════════════
XGBoost predictive model incorporating the new 2023 historical baseline
fatigue feature to evaluate predictive lift.

Parameters:
  - max_depth=3, n_estimators=100, learning_rate=0.05
  - scale_pos_weight to handle ~0.7% class imbalance.

Train: Weeks 1-35 (2024)
Test:  Weeks 36-52 (2024)
════════════════════════════════════════════════════════════════════════
"""
import logging
import sys
from pathlib import Path

import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, precision_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data" / "derived"
PANEL_PQ = DERIVED / "exploratory_baseline_panel_2024.parquet"
HIST_PQ = DERIVED / "historical_sr_features.parquet"

SEP = "=" * 68

def main():
    log.info(SEP)
    log.info("XGBOOST MODEL V2: INCORPORATING HISTORICAL 2023 FATIGUE")
    log.info(SEP)
    
    if not PANEL_PQ.exists() or not HIST_PQ.exists():
        log.error("Required parquet files missing.")
        sys.exit(1)
        
    df = pd.read_parquet(PANEL_PQ)
    hist = pd.read_parquet(HIST_PQ)
    
    # Merge 2023 Historical Fatigue
    df = df.merge(hist, on='edge_id', how='left')
    df['historical_onset_count_2023'] = df['historical_onset_count_2023'].fillna(0).astype(int)
    
    # Sort for rolling features
    df = df.sort_values(by=['edge_id', 'iso_week']).reset_index(drop=True)
    df['rolling_4wk_onsets'] = df.groupby('edge_id')['is_new_sr_onset'].transform(
        lambda x: x.shift(1).rolling(window=4, min_periods=1).sum().fillna(0)
    )
    
    # Engineer Base Features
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
    
    # Temporal Split
    train_mask = model_df['iso_week'] <= 35
    test_mask = model_df['iso_week'] > 35
    
    X_train = model_df.loc[train_mask, feature_cols]
    y_train = model_df.loc[train_mask, 'is_new_sr_onset']
    
    X_test = model_df.loc[test_mask, feature_cols]
    y_test = model_df.loc[test_mask, 'is_new_sr_onset']
    
    # Inverse Class Ratio
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos = n_neg / n_pos if n_pos > 0 else 1
    
    xgb_model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=3,
        learning_rate=0.05,
        scale_pos_weight=scale_pos,
        eval_metric="aucpr",
        random_state=42,
        use_label_encoder=False
    )
    
    xgb_model.fit(X_train, y_train)
    
    y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
    
    pr_auc = average_precision_score(y_test, y_pred_proba)
    
    top_5_idx = np.argsort(y_pred_proba)[-5:]
    top_5_actuals = y_test.iloc[top_5_idx].values
    top_5_precision = np.mean(top_5_actuals)
    
    print("\n" + SEP)
    print("XGBOOST PREDICTIVE MODEL (V2) RESULTS")
    print(SEP)
    print(f"PR-AUC Score:      {pr_auc:.4f}")
    print(f"Top-5 Precision:   {top_5_precision:.4f}  ({int(top_5_actuals.sum())}/5 correctly predicted)")
    print("-" * 68)
    
    importances = xgb_model.feature_importances_
    feat_imp = pd.DataFrame({
        'Feature': feature_cols,
        'Importance (Gain)': importances
    }).sort_values('Importance (Gain)', ascending=False)
    
    print("FEATURE IMPORTANCE RANKINGS:")
    for idx, row in feat_imp.iterrows():
        bar_len = int(row['Importance (Gain)'] * 50)
        bar = '█' * bar_len
        print(f"{row['Feature']:>30} | {row['Importance (Gain)']:>6.4f} | {bar}")
        
    print(SEP)

if __name__ == "__main__":
    main()
