#!/usr/bin/env python3
"""
10-predictive-xgboost.py
════════════════════════════════════════════════════════════════════════
XGBoost predictive model for SR onset risk (Direction 3).
Incorporates a rolling 4-week historical memory feature to capture
localized track degradation memory.

Parameters:
  - max_depth=3, n_estimators=100, learning_rate=0.05 (strict regularization)
  - scale_pos_weight to handle extreme ~0.7% class imbalance.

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

# ── Logging ────────────────────────────────────────────────────────────────────
logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger(__name__)

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data" / "derived"
PANEL_PQ = DERIVED / "exploratory_baseline_panel_2024.parquet"

SEP = "=" * 68

def main():
    log.info(SEP)
    log.info("PREDICTIVE XGBOOST: SPEED RESTRICTION ONSET RISK")
    log.info(SEP)
    
    if not PANEL_PQ.exists():
        log.error(f"Panel not found: {PANEL_PQ}")
        sys.exit(1)
        
    df = pd.read_parquet(PANEL_PQ)
    
    # 1. Feature Engineering: Rolling 4-week historical memory
    # Sort carefully to ensure rolling applies chronologically per edge
    df = df.sort_values(by=['edge_id', 'iso_week']).reset_index(drop=True)
    
    # Shift(1) ensures we don't leak the current week's target into the feature
    df['rolling_4wk_onsets'] = df.groupby('edge_id')['is_new_sr_onset'].transform(
        lambda x: x.shift(1).rolling(window=4, min_periods=1).sum().fillna(0)
    )
    
    # 2. Re-create Base Features (same as Logistic Regression)
    df['line'] = df['route_id'].apply(lambda x: 'Green' if 'Green' in str(x) else str(x))
    line_dummies = pd.get_dummies(df['line'], prefix='line', drop_first=True, dtype=int)
    
    df['is_landfill'] = (df['substrate_class'] == 'Landfill').astype(int)
    df['is_glacial_till'] = (df['substrate_class'] == 'Glacial_Till').astype(int)
    df['landfill_x_maxtemp'] = df['is_landfill'] * df['max_temp_c']
    df['till_x_freezethaw'] = df['is_glacial_till'] * df['freeze_thaw_days']
    
    # 3. Define Feature Space
    feature_cols = [
        'max_temp_c', 
        'freeze_thaw_days',
        'landfill_x_maxtemp',
        'till_x_freezethaw',
        'rolling_4wk_onsets'
    ] + list(line_dummies.columns)
    
    model_df = pd.concat([df[['iso_week', 'is_new_sr_onset'] + feature_cols[:5]], line_dummies], axis=1)
    
    # 4. Temporal Split
    train_mask = model_df['iso_week'] <= 35
    test_mask = model_df['iso_week'] > 35
    
    X_train = model_df.loc[train_mask, feature_cols]
    y_train = model_df.loc[train_mask, 'is_new_sr_onset']
    
    X_test = model_df.loc[test_mask, feature_cols]
    y_test = model_df.loc[test_mask, 'is_new_sr_onset']
    
    log.info(f"Train Set: {len(X_train)} rows | Test Set: {len(X_test)} rows")
    
    # Calculate scale_pos_weight
    n_neg = (y_train == 0).sum()
    n_pos = (y_train == 1).sum()
    scale_pos = n_neg / n_pos if n_pos > 0 else 1
    log.info(f"Class imbalance: {n_neg} negatives / {n_pos} positives -> scale_pos_weight = {scale_pos:.2f}")
    
    # 5. Fit XGBoost Model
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
    
    # 6. Evaluation
    y_pred_proba = xgb_model.predict_proba(X_test)[:, 1]
    
    pr_auc = average_precision_score(y_test, y_pred_proba)
    
    top_5_idx = np.argsort(y_pred_proba)[-5:]
    top_5_actuals = y_test.iloc[top_5_idx].values
    top_5_precision = np.mean(top_5_actuals)
    
    print("\n" + SEP)
    print("XGBOOST PREDICTIVE MODEL RESULTS")
    print(SEP)
    print(f"PR-AUC Score:      {pr_auc:.4f}")
    print(f"Top-5 Precision:   {top_5_precision:.4f}  ({int(top_5_actuals.sum())}/5 correctly predicted)")
    print("-" * 68)
    
    # 7. Feature Importance Ranking
    importances = xgb_model.feature_importances_
    feat_imp = pd.DataFrame({
        'Feature': feature_cols,
        'Importance (Gain)': importances
    }).sort_values('Importance (Gain)', ascending=False)
    
    print("FEATURE IMPORTANCE RANKINGS:")
    for idx, row in feat_imp.iterrows():
        bar_len = int(row['Importance (Gain)'] * 50)  # simple ASCII bar
        bar = '█' * bar_len
        print(f"{row['Feature']:>20} | {row['Importance (Gain)']:>6.4f} | {bar}")
        
    print(SEP)

if __name__ == "__main__":
    main()
