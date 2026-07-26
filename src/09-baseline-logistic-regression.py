#!/usr/bin/env python3
"""
09-baseline-logistic-regression.py
════════════════════════════════════════════════════════════════════════
Penalized Logistic Regression testing the seasonal mechanism divergence:
  - Is Landfill selectively vulnerable to summer max temperatures?
  - Is Glacial Till selectively vulnerable to winter freeze-thaw cycles?

Features:
  1. Transit line dummy variables (baseline confounding control)
  2. Weekly maximum temperature & freeze-thaw days
  3. Interactions: is_landfill × max_temp, is_glacial_till × freeze_thaw

Train: Weeks 1-35 (2024)
Test:  Weeks 36-52 (2024)
════════════════════════════════════════════════════════════════════════
"""
import logging
import sys
from pathlib import Path

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_score
from sklearn.preprocessing import StandardScaler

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
    log.info("BASELINE LOGISTIC REGRESSION: SEASONAL INTERACTION MECHANISMS")
    log.info(SEP)
    
    if not PANEL_PQ.exists():
        log.error(f"Panel not found: {PANEL_PQ}")
        sys.exit(1)
        
    df = pd.read_parquet(PANEL_PQ)
    
    # 1. Create Baseline Confounding Dummies (Transit Lines)
    # df['route_id'] has values like 'Red', 'Orange', 'Blue', 'Green-B', etc.
    # Group Green lines together for simplicity, or use raw dummies.
    df['line'] = df['route_id'].apply(lambda x: 'Green' if 'Green' in str(x) else str(x))
    line_dummies = pd.get_dummies(df['line'], prefix='line', drop_first=True, dtype=int)
    
    # 2. Create Substrate Indicators & Interaction Terms
    df['is_landfill'] = (df['substrate_class'] == 'Landfill').astype(int)
    df['is_glacial_till'] = (df['substrate_class'] == 'Glacial_Till').astype(int)
    
    df['landfill_x_maxtemp'] = df['is_landfill'] * df['max_temp_c']
    df['till_x_freezethaw'] = df['is_glacial_till'] * df['freeze_thaw_days']
    
    # 3. Define Feature Space
    feature_cols = [
        'max_temp_c', 
        'freeze_thaw_days',
        'landfill_x_maxtemp',
        'till_x_freezethaw'
    ] + list(line_dummies.columns)
    
    # Combine everything into a clean modelling dataframe
    model_df = pd.concat([df[['iso_week', 'is_new_sr_onset'] + ['max_temp_c', 'freeze_thaw_days', 'landfill_x_maxtemp', 'till_x_freezethaw']], line_dummies], axis=1)
    
    # Drop any potential NaNs (though assertions in previous scripts guarantee none)
    model_df = model_df.dropna()
    
    # 4. Temporal Split (Train: W1-35, Test: W36-52)
    train_mask = model_df['iso_week'] <= 35
    test_mask = model_df['iso_week'] > 35
    
    X_train = model_df.loc[train_mask, feature_cols]
    y_train = model_df.loc[train_mask, 'is_new_sr_onset']
    
    X_test = model_df.loc[test_mask, feature_cols]
    y_test = model_df.loc[test_mask, 'is_new_sr_onset']
    
    log.info(f"Train Set: {len(X_train)} rows (Weeks 1-35)")
    log.info(f"Test Set:  {len(X_test)} rows (Weeks 36-52)")
    log.info(f"Train Positives: {y_train.sum()} | Test Positives: {y_test.sum()}")
    
    # Standardize continuous features to make coefficients comparable
    scaler = StandardScaler()
    continuous_cols = ['max_temp_c', 'freeze_thaw_days', 'landfill_x_maxtemp', 'till_x_freezethaw']
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    
    X_train_scaled[continuous_cols] = scaler.fit_transform(X_train[continuous_cols])
    X_test_scaled[continuous_cols] = scaler.transform(X_test[continuous_cols])
    
    # 5. Fit Penalized Logistic Regression
    # L2 Ridge penalty with 'balanced' class weights to handle extreme 0.7% positive class
    log_reg = LogisticRegression(
        penalty='l2', 
        C=1.0, 
        class_weight='balanced', 
        solver='lbfgs', 
        max_iter=1000,
        random_state=42
    )
    
    log_reg.fit(X_train_scaled, y_train)
    
    # 6. Evaluation
    y_pred_proba = log_reg.predict_proba(X_test_scaled)[:, 1]
    
    # PR-AUC
    pr_auc = average_precision_score(y_test, y_pred_proba)
    
    # Top-5 Precision
    # Get indices of top 5 highest probabilities
    top_5_idx = np.argsort(y_pred_proba)[-5:]
    top_5_actuals = y_test.iloc[top_5_idx].values
    top_5_precision = np.mean(top_5_actuals)
    
    # 7. Coefficient Extraction
    coefs = pd.DataFrame({
        'Feature': feature_cols,
        'Log-Odds Coef': log_reg.coef_[0]
    }).sort_values('Log-Odds Coef', ascending=False)
    
    print("\n" + SEP)
    print("LOGISTIC REGRESSION RESULTS")
    print(SEP)
    print(f"PR-AUC Score:      {pr_auc:.4f}")
    print(f"Top-5 Precision:   {top_5_precision:.4f}  ({int(top_5_actuals.sum())}/5 correctly predicted)")
    print("-" * 68)
    print("MODEL COEFFICIENTS (Standardized):")
    print(coefs.to_string(index=False))
    print(SEP)
    
    # Verify the interaction hypotheses
    landfill_coef = coefs.loc[coefs['Feature'] == 'landfill_x_maxtemp', 'Log-Odds Coef'].values[0]
    till_coef = coefs.loc[coefs['Feature'] == 'till_x_freezethaw', 'Log-Odds Coef'].values[0]
    
    print("HYPOTHESIS CHECK:")
    print(f"1. Landfill x Max Temp Log-Odds: {landfill_coef:.4f} " + 
          ("(Positive -> Heat increases risk on Landfill)" if landfill_coef > 0 else ""))
    print(f"2. Till x Freeze-Thaw Log-Odds:  {till_coef:.4f} " + 
          ("(Positive -> Freeze-thaw increases risk on Till)" if till_coef > 0 else ""))

if __name__ == "__main__":
    main()
