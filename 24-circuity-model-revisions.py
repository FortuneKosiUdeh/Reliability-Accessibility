"""
24-circuity-model-revisions.py
==============================
Executes model revisions for the geometric speed penalty paper:
1. Add stop density control
2. Add segment length control & check VIF
3. Test non-linearity (quadratic circuity)
4. Outlier exclusion robustness
5. Generate summary table
"""

import pandas as pd
import numpy as np
import statsmodels.formula.api as smf
from statsmodels.stats.outliers_influence import variance_inflation_factor
from patsy import dmatrices
from pathlib import Path

out_dir = Path('model_revisions_20260726')
out_dir.mkdir(exist_ok=True)
data_dir = Path('data/derived/mbta_network')

df = pd.read_csv(data_dir / 'circuity_regression_data.csv')

# --- DATA PREP ---
# The segments are stop-to-stop. Thus, there is 1 spacing per segment length.
df['segment_length_km'] = df['route_dist_m'] / 1000.0
df['stops_per_km'] = 1.0 / df['segment_length_km']
df['circuity_ratio_squared'] = df['circuity_ratio'] ** 2

# Original Model (Model 1)
# Note: The original reported in the prompt had 'is_peak' implicitly or explicitly. 
# The prompt says: "Also test adding `is_peak` as a control if it's available in the dataset."
# We will include it.
mod1 = smf.ols("speed_mph ~ circuity_ratio + C(branch) + is_peak", data=df).fit(cov_type="HC3")

# --- TASK 1: ADD STOP DENSITY ---
mod2 = smf.ols("speed_mph ~ circuity_ratio + stops_per_km + C(branch) + is_peak", data=df).fit(cov_type="HC3")
print("=== TASK 1: ADD STOP DENSITY ===")
print(mod2.summary().tables[1])
print(f"Old circuity coef: {mod1.params['circuity_ratio']:.2f}")
print(f"New circuity coef: {mod2.params['circuity_ratio']:.2f}")
print(f"Stop density p-value: {mod2.pvalues['stops_per_km']:.4f}\n")

# --- TASK 2: ADD SEGMENT LENGTH ---
mod3 = smf.ols("speed_mph ~ circuity_ratio + stops_per_km + segment_length_km + C(branch) + is_peak", data=df).fit(cov_type="HC3")
print("=== TASK 2: ADD SEGMENT LENGTH ===")
print(mod3.summary().tables[1])

# VIF Calculation
y, X = dmatrices("speed_mph ~ circuity_ratio + stops_per_km + segment_length_km + C(branch) + is_peak", data=df, return_type='dataframe')
vif_data = pd.DataFrame()
vif_data["feature"] = X.columns
vif_data["VIF"] = [variance_inflation_factor(X.values, i) for i in range(len(X.columns))]
print("\nVIF Table:")
print(vif_data[vif_data['feature'].isin(['circuity_ratio', 'stops_per_km', 'segment_length_km'])])
print("\n")

# --- TASK 3: NON-LINEARITY ---
mod_quad = smf.ols("speed_mph ~ circuity_ratio + circuity_ratio_squared + stops_per_km + segment_length_km + C(branch) + is_peak", data=df).fit(cov_type="HC3")
p_quad = mod_quad.pvalues['circuity_ratio_squared']
print("=== TASK 3: NON-LINEARITY ===")
print(f"Quadratic term p-value: {p_quad:.4f}")
if p_quad < 0.10:
    print("Keeping quadratic term in Model 4.")
    mod4 = mod_quad
    if mod4.params['circuity_ratio_squared'] > 0:
        print("Shape: Decelerating penalty (curve flattens out).")
    else:
        print("Shape: Accelerating penalty (curve steepens).")
else:
    print("Dropping quadratic term (p >= 0.10). Model 4 will revert to Model 3.")
    mod4 = mod3
print("\n")

# --- TASK 4: OUTLIER EXCLUSION ---
print("=== TASK 4: OUTLIER EXCLUSION ===")
max_circ = df['circuity_ratio'].max()
df_no_max = df[df['circuity_ratio'] < max_circ]
mod_no_max = smf.ols(mod4.model.formula, data=df_no_max).fit(cov_type="HC3")
print(f"Excluding max value ({max_circ:.3f}): Circuity coef = {mod_no_max.params['circuity_ratio']:.2f} (p={mod_no_max.pvalues['circuity_ratio']:.4f})")

p95 = df['circuity_ratio'].quantile(0.95)
df_no_top5 = df[df['circuity_ratio'] <= p95]
mod5 = smf.ols(mod4.model.formula, data=df_no_top5).fit(cov_type="HC3")
print(f"Excluding top 5% (>{p95:.3f}): Circuity coef = {mod5.params['circuity_ratio']:.2f} (p={mod5.pvalues['circuity_ratio']:.4f})\n")


# --- TASK 5: SUMMARY TABLE ---
models = [mod1, mod2, mod3, mod4, mod5]
names = ['Model 1 (Orig)', 'Model 2 (+Density)', 'Model 3 (+Length)', 'Model 4 (Quad/Base)', 'Model 5 (No Top 5%)']

records = []
for name, m in zip(names, models):
    # Safe fetch for coefs that might not exist in all models
    c_coef = m.params.get('circuity_ratio', np.nan)
    c_se = m.bse.get('circuity_ratio', np.nan)
    c_p = m.pvalues.get('circuity_ratio', np.nan)
    
    records.append({
        'Model': name,
        'Circuity_Coef': round(c_coef, 3) if pd.notna(c_coef) else np.nan,
        'Circuity_SE': round(c_se, 3) if pd.notna(c_se) else np.nan,
        'Circuity_p': round(c_p, 4) if pd.notna(c_p) else np.nan,
        'R_squared': round(m.rsquared, 3),
        'AIC': round(m.aic, 1),
        'BIC': round(m.bic, 1),
        'N': int(m.nobs)
    })

comp_df = pd.DataFrame(records)
comp_df.to_csv(out_dir / 'model_comparison_table.csv', index=False)

print("=== TASK 5: SUMMARY TABLE ===")
print(comp_df.to_string(index=False))
print(f"\nSaved to {out_dir / 'model_comparison_table.csv'}")
