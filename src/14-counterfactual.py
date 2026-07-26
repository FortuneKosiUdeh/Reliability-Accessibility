"""
14-counterfactual.py
====================
Counterfactual policy simulations for high-poverty MBTA stations.

IMPORTANT METHODOLOGICAL NOTE (read before interpreting results):
-----------------------------------------------------------------
accessibility_loss = wait_80 - wait_sched = 0.42 × std_hw

This means accessibility_loss is algebraically INDEPENDENT of median_headway /
wait_sched. Reducing scheduled frequency (Scenario 2) does NOT change the
regression model prediction of accessibility_loss. It does, however, change
the TOTAL wait burden (wait_80) that riders experience.

Therefore we use two distinct estimation strategies:
  Scenario 1 (Reliability fix): Use the fitted regression model — valid because
    variance_scaled enters the model directly.
  Scenario 2 (Frequency fix):   Bypass the regression and compute effects
    directly from the time-budget decay model (the jobs calculation), because
    the regression was not designed to answer a headway-level question.

Jobs recovery uses the 45-min time-budget decay model:
  jobs_reachable = max(0, (2700 - wait) / 2700) × jobs_in_tract
where 'wait' = wait_80 for the current state and the counterfactual state.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import statsmodels.formula.api as smf
from pathlib import Path

BUDGET = 2700          # 45-minute time budget in seconds
ROOT = Path(__file__).resolve().parent.parent
DERIVED = ROOT / "data/derived/mbta_network"

# ── 1. Load data ──────────────────────────────────────────────────────────────
df = pd.read_csv(DERIVED / "h1_regression_data.csv")
df = df[~df["station_name"].isin(["Ashmont", "Heath Street"])].copy()
df = df.dropna(subset=["mean_headway_variance", "wait_sched", "poverty_rate"]).copy()

if "variance_scaled" not in df.columns:
    df["variance_scaled"] = df["mean_headway_variance"] / 10000

# Merge LODES jobs
lodes = pd.read_csv(ROOT / "data/raw/lodes/ma_wac_S000_JT00_2021.csv")
lodes["tract_fips"] = lodes["w_geocode"].astype(str).str.zfill(15).str[:11].astype(int)
tract_jobs = lodes.groupby("tract_fips")["C000"].sum().reset_index()
tract_jobs.columns = ["tract_fips", "jobs_in_tract"]
df = df.merge(tract_jobs, on="tract_fips", how="left")
df["jobs_in_tract"] = df["jobs_in_tract"].fillna(df["jobs_in_tract"].median())

# Poverty quartiles
df["poverty_q"] = pd.qcut(df["poverty_rate"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])

# ── 2. Fit the regression model ───────────────────────────────────────────────
print("=== COUNTERFACTUAL SIMULATIONS ===\n")
print("Refitting regression model: accessibility_loss ~ variance_scaled * poverty_rate + C(line_clean)")

mod = smf.ols("accessibility_loss ~ variance_scaled * poverty_rate + C(line_clean)", data=df)
res = mod.fit(cov_type="cluster", cov_kwds={"groups": df["line_clean"]})
print(f"  R² = {res.rsquared:.3f}, N = {len(df)}\n")

print("METHODOLOGICAL ASSUMPTIONS:")
print("  1. The regression is extrapolating within its training data — Q4 stations shifted to")
print("     median variance are within the observed support of variance_scaled.")
print("  2. Line fixed effects are held at each station's actual line.")
print("  3. Scenario 2 uses direct computation, not the regression, because wait_sched")
print("     does not enter the regression model (accessibility_loss is independent of it).")
print("  4. Job recovery assumes jobs_in_tract is fixed (no induced demand).\n")

# ── 3. Isolate Q4 stations ────────────────────────────────────────────────────
q4 = df[df["poverty_q"] == "Q4"].copy()
# Exclude Union Square which is an extreme outlier (median_headway = 2562s = GLX launch artifact)
q4_clean = q4[q4["station_name"] != "Union Square"].copy()
print(f"Q4 stations: {len(q4)} total, {len(q4_clean)} after excluding Union Square outlier\n")

# ── Helper: jobs reachable ────────────────────────────────────────────────────
def jobs_reach(wait_s, jobs):
    frac = np.maximum(0, (BUDGET - wait_s) / BUDGET)
    return frac * jobs

# ── 4. SCENARIO 1: Reliability Improvement ───────────────────────────────────
med_var = df["variance_scaled"].median()
print(f"--- SCENARIO 1: Reliability Improvement ---")
print(f"  Intervention: reduce Q4 variance_scaled → median = {med_var:.4f} (all stations)\n")

s1 = q4_clean.copy()
s1["cf_variance_scaled"] = med_var              # counterfactual variance
# Counterfactual std_hw implied by new variance
s1["cf_std_hw"] = np.sqrt(s1["cf_variance_scaled"] * 10000)
s1["cf_wait_80"] = (s1["median_headway"] + 0.84 * s1["cf_std_hw"]) / 2
s1["cf_accessibility_loss"] = res.predict(
    s1.assign(variance_scaled=s1["cf_variance_scaled"])
)
s1["reduction_s1"] = s1["accessibility_loss"] - s1["cf_accessibility_loss"]

# Job recovery via decay model
s1["jobs_actual"]   = jobs_reach(s1["wait_80"],    s1["jobs_in_tract"])
s1["jobs_cf_s1"]    = jobs_reach(s1["cf_wait_80"], s1["jobs_in_tract"])
s1["jobs_gained_s1"] = s1["jobs_cf_s1"] - s1["jobs_actual"]

# ── 5. SCENARIO 2: Frequency Improvement ─────────────────────────────────────
med_wait_sched = df["wait_sched"].median()
print(f"--- SCENARIO 2: Frequency Improvement ---")
print(f"  Intervention: reduce Q4 wait_sched → median = {med_wait_sched:.1f}s (all stations)")
print(f"  NOTE: Uses direct decay model — regression cannot capture frequency changes.\n")

s2 = q4_clean.copy()
s2["cf_wait_sched"] = np.minimum(s2["wait_sched"], med_wait_sched)  # only improve, don't worsen
s2["cf_median_headway"] = s2["cf_wait_sched"] * 2
# std_hw unchanged (reliability is same; we only boosted frequency)
s2["cf_wait_80"] = (s2["cf_median_headway"] + 0.84 * s2["std_hw"]) / 2
# accessibility_loss changes because wait_80 changes (even though regression model wouldn't show this)
s2["cf_accessibility_loss"] = s2["cf_wait_80"] - s2["cf_wait_sched"]
s2["reduction_s2"] = s2["accessibility_loss"] - s2["cf_accessibility_loss"]

# Job recovery
s2["jobs_actual"]    = jobs_reach(s2["wait_80"],    s2["jobs_in_tract"])
s2["jobs_cf_s2"]     = jobs_reach(s2["cf_wait_80"], s2["jobs_in_tract"])
s2["jobs_gained_s2"] = s2["jobs_cf_s2"] - s2["jobs_actual"]

# ── 6. Print Tables ───────────────────────────────────────────────────────────
def print_table(frame, scenario, red_col, jobs_col):
    print(f"\n=== {scenario}: Station-Level Results ===")
    hdr = f"{'Station':<28} | {'Poverty':<8} | {'Actual Loss':<12} | {'CF Loss':<10} | {'Reduction':<11} | Jobs Gained"
    print("-" * len(hdr))
    print(hdr)
    print("-" * len(hdr))
    for _, r in frame.sort_values(red_col, ascending=False).iterrows():
        cf_loss = r["accessibility_loss"] - r[red_col]
        print(f"{r['station_name']:<28} | {r['poverty_rate']:<8.3f} | "
              f"{r['accessibility_loss']:<12.1f} | {cf_loss:<10.1f} | "
              f"{r[red_col]:<11.1f} | {r[jobs_col]:,.0f}")

print_table(s1, "SCENARIO 1 (Reliability Fix)", "reduction_s1", "jobs_gained_s1")
print_table(s2, "SCENARIO 2 (Frequency Fix)",  "reduction_s2", "jobs_gained_s2")

# ── 7. Summary Statistics ─────────────────────────────────────────────────────
total_red_s1 = s1["reduction_s1"].sum()
total_red_s2 = s2["reduction_s2"].sum()
total_jobs_s1 = s1["jobs_gained_s1"].sum()
total_jobs_s2 = s2["jobs_gained_s2"].sum()

print("\n=== SUMMARY COMPARISON ===")
header = f"{'Metric':<35} | {'Scenario 1 (Reliability)':<26} | {'Scenario 2 (Frequency)'}"
print("-" * len(header))
print(header)
print("-" * len(header))

rows = [
    ("Total reduction (s)", f"{total_red_s1:,.1f}", f"{total_red_s2:,.1f}"),
    ("Mean reduction per station (s)", f"{s1['reduction_s1'].mean():,.1f}", f"{s2['reduction_s2'].mean():,.1f}"),
    ("Median reduction (s)", f"{s1['reduction_s1'].median():,.1f}", f"{s2['reduction_s2'].median():,.1f}"),
    ("Range reduction (s)", f"{s1['reduction_s1'].min():.1f}–{s1['reduction_s1'].max():.1f}",
                             f"{s2['reduction_s2'].min():.1f}–{s2['reduction_s2'].max():.1f}"),
    ("Total jobs regained", f"{total_jobs_s1:,.0f}", f"{total_jobs_s2:,.0f}"),
    ("Mean jobs/station", f"{s1['jobs_gained_s1'].mean():,.0f}", f"{s2['jobs_gained_s2'].mean():,.0f}"),
    ("Range jobs gained", f"{s1['jobs_gained_s1'].min():.0f}–{s1['jobs_gained_s1'].max():.0f}",
                          f"{s2['jobs_gained_s2'].min():.0f}–{s2['jobs_gained_s2'].max():.0f}"),
]
for r in rows:
    print(f"{r[0]:<35} | {r[1]:<26} | {r[2]}")

# ── 8. Figure ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 3, figsize=(16, 6))

# -- Panel A: Reduction by station (side-by-side bars)
stations_sorted = s1.set_index("station_name")["reduction_s1"].sort_values(ascending=True).index
s1_vals = s1.set_index("station_name").loc[stations_sorted, "reduction_s1"].values
s2_idx  = s2.set_index("station_name")
s2_vals = [s2_idx.loc[st, "reduction_s2"] if st in s2_idx.index else 0 for st in stations_sorted]

y = np.arange(len(stations_sorted))
axes[0].barh(y + 0.2, s1_vals, 0.4, label="Scenario 1\n(Reliability)", color="#4e79a7", alpha=0.85)
axes[0].barh(y - 0.2, s2_vals, 0.4, label="Scenario 2\n(Frequency)",  color="#e15759", alpha=0.85)
axes[0].set_yticks(y)
axes[0].set_yticklabels(stations_sorted, fontsize=6.5)
axes[0].set_xlabel("Accessibility Loss Reduction (seconds)")
axes[0].set_title("A. Loss Reduction by Station")
axes[0].legend(fontsize=8)
axes[0].axvline(0, color="black", lw=0.8)

# -- Panel B: Jobs gained scatter
ax2 = axes[1]
merged_jobs = s1[["station_name", "poverty_rate", "jobs_gained_s1"]].merge(
    s2[["station_name", "jobs_gained_s2"]], on="station_name", how="inner"
)
sc = ax2.scatter(merged_jobs["jobs_gained_s1"], merged_jobs["jobs_gained_s2"],
                 c=merged_jobs["poverty_rate"], cmap="RdYlGn_r",
                 s=80, edgecolors="k", linewidths=0.4, alpha=0.85)
lims = [min(merged_jobs[["jobs_gained_s1","jobs_gained_s2"]].min()),
        max(merged_jobs[["jobs_gained_s1","jobs_gained_s2"]].max())]
ax2.plot(lims, lims, "k--", lw=1, alpha=0.5, label="1:1 line")
plt.colorbar(sc, ax=ax2, label="Poverty Rate")
ax2.set_xlabel("Jobs Gained — Scenario 1 (Reliability)")
ax2.set_ylabel("Jobs Gained — Scenario 2 (Frequency)")
ax2.set_title("B. Jobs Gained: S1 vs S2")
ax2.legend(fontsize=8)

# -- Panel C: Summary bar
ax3 = axes[2]
scenarios = ["Scenario 1\nReliability Fix", "Scenario 2\nFrequency Fix"]
total_jobs = [total_jobs_s1, total_jobs_s2]
colors = ["#4e79a7", "#e15759"]
bars = ax3.bar(scenarios, total_jobs, color=colors, edgecolor="black", linewidth=0.7, width=0.5)
ax3.set_ylabel("Total Jobs Regained Across Q4 Stations")
ax3.set_title("C. Total Jobs Regained by Scenario")
ax3.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))
for bar, val in zip(bars, total_jobs):
    ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 20,
             f"{val:,.0f}", ha="center", va="bottom", fontsize=10, fontweight="bold")

pct_diff = ((total_jobs_s2 / total_jobs_s1) - 1) * 100 if total_jobs_s1 > 0 else 0
ax3.annotate(f"S2 yields {abs(pct_diff):.0f}% {'more' if pct_diff >= 0 else 'fewer'}\njobs vs S1",
             xy=(0.5, 0.75), xycoords="axes fraction", ha="center", fontsize=10,
             bbox=dict(boxstyle="round,pad=0.3", fc="lightyellow", ec="gray"))

plt.suptitle("MBTA Counterfactual Policy Simulations — High-Poverty (Q4) Stations",
             fontsize=13, fontweight="bold")
plt.tight_layout()
fig_path = DERIVED / "counterfactual_simulations.png"
plt.savefig(fig_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"\nSaved figure: {fig_path}")

# ── 9. Final Summary Narrative ────────────────────────────────────────────────
winner = "frequency" if total_jobs_s2 >= total_jobs_s1 else "reliability"
pct_more = abs(((max(total_jobs_s1, total_jobs_s2) / min(total_jobs_s1, total_jobs_s2)) - 1) * 100)

print(f"""
=== SUMMARY STATEMENTS FOR PAPER ===

"If reliability in high-poverty stations improved to the median level,
 total accessibility loss would decrease by {total_red_s1:,.0f} seconds across
 {len(s1)} Q4 stations, regaining {total_jobs_s1:,.0f} local jobs
 (mean {s1['jobs_gained_s1'].mean():,.0f}, range {s1['jobs_gained_s1'].min():.0f}–{s1['jobs_gained_s1'].max():.0f} jobs per station)."

"If scheduled frequency in high-poverty stations improved to the median level,
 total accessibility loss would decrease by {total_red_s2:,.0f} seconds across
 {len(s2)} Q4 stations, regaining {total_jobs_s2:,.0f} local jobs
 (mean {s2['jobs_gained_s2'].mean():,.0f}, range {s2['jobs_gained_s2'].min():.0f}–{s2['jobs_gained_s2'].max():.0f} jobs per station)."

"The {winner} improvement scenario yields {pct_more:.0f}% more job recovery
 than the {'reliability' if winner == 'frequency' else 'frequency'} improvement scenario."

METHODOLOGICAL CAVEATS FOR METHODS SECTION:
 • Scenario 1 uses regression extrapolation (R²=0.951); predictions assume the linear
   interaction structure holds at counterfactual variance levels.
 • Scenario 2 bypasses the regression (by design): accessibility_loss is algebraically
   independent of median_headway, so only the direct time-budget decay model captures
   frequency improvements.
 • Both scenarios assume no induced demand and no spillover to non-Q4 stations.
 • Union Square excluded from Q4 analysis (median_headway=2562s — GLX launch artifact).
 • Jobs counts use LODES 2021 own-tract employment — a conservative spatial proxy.
""")
