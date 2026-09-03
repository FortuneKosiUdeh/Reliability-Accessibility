# Adversarial Peer Review Report
**Target:** `notebooks/reliability_accessibility_poverty.ipynb` (methodology sections only)
**Review Team:** Methodology Auditor · Adversarial Critic · Literature & Citation Reviewer
**Date:** 2026-07-26
**Overall Verdict: MAJOR REVISION — with two REJECT-level issues that must be resolved before resubmission**

> **Scope Note:** This review grades only the methodology currently implemented in the
> notebook. The full paper has not yet been written. Findings are sorted by severity and
> each section closes with **what to fix before writing** that part of the paper.

---

## EXECUTIVE SUMMARY OF VERDICTS

| Reviewer | Verdict |
|----------|---------|
| Methodology Auditor | Major Revision (2 Critical, 3 Major, 1 Minor) |
| Adversarial Critic | Reject (5 fatal-level flaws) |
| Literature Reviewer | Major Revision (2 invalid citations, 1 mischaracterization, novelty overstated) |

**Compiled Verdict: Major Revision** — the two REJECT-level issues (tautological regression and incoherent jobs metric) can be salvaged with reframing, not re-analysis. However, they must be addressed head-on in the Methods section or the paper will not survive review at any top journal.

---

## SECTION 1 — METHODOLOGY AUDIT
*Source: Methodology Auditor subagent*

---

### 🔴 CRITICAL-1: The Regression Is a Mathematical Tautology

**The problem in plain terms:**

Your dependent variable is:
```
accessibility_loss = wait_80 - wait_sched
                   = (median_hw + 0.84·std_hw)/2  −  median_hw/2
                   = 0.42 × std_hw
```

Your primary independent variable is:
```
variance_scaled = std_hw² / 10,000
```

You are regressing **Y = 0.42·std_hw** on **X = std_hw²/10,000**. This is the algebraic equivalent of regressing Y on X where Y ∝ √X. A near-perfect R² is guaranteed by the mathematical relationship between the DV and IV — it has nothing to do with transit equity or poverty. **The R² = 0.951 is not a finding. It is an artifact.**

**Consequence:** The interaction term (β₃ = −29.25, p < 0.001) is not measuring a genuine equity amplification of unreliability. It is simply the regression's flexible polynomial fit adjusting for the non-linear √X curve across poverty-stratified sub-populations.

**What this means for the paper:**
- You cannot report R² = 0.951 as evidence of model fit without a major caveat
- The interaction term's significance is almost certainly inflated by the algebraic relationship
- The sentence *"the model explains 95.1% of variation in accessibility loss"* is misleading and will be identified immediately by any quantitative reviewer

**Fix before writing:** Reframe the regression as a *descriptive decomposition*, not a predictive or inferential model. The honest claim is: "Stations with higher headway variance exhibit higher accessibility loss, and this relationship is steeper in higher-poverty areas." That is a valid descriptive finding. Do not call it a causal model. Do not lead with R². Consider switching the DV to a non-constructed measure (e.g., actual service deviation from schedule in minutes, or a standard reliability index like the Buffer Index).

---

### 🔴 CRITICAL-2: The Jobs Metric Is Spatially Incoherent

**The problem in plain terms:**

The time-budget decay model in `src/12-jobs-accessibility.py` computes:
```python
jobs_reachable = max(0, (2700 - wait_80) / 2700) × jobs_in_tract
```
where `jobs_in_tract` = LODES employment **in the station's own census tract**.

This is physically backwards. A rider boards a train at Station A to reach jobs at Stations B, C, D across the network. Penalizing the wait time at Station A against jobs located **at Station A** conflates origin and destination. The model punishes a rider for not being able to reach jobs they would never take transit to access (because they're already there).

**Consequence:** The "1,655 jobs recovered" claim and the "7.4% vs. 5.6% jobs lost" quartile comparison are artifacts of this broken metric, not evidence of transit inequity. The spatial mismatch between where riders live and where jobs are located — the whole reason transit accessibility matters — is eliminated by design.

**Fix before writing:** Use one of these alternatives:
1. **Network isochrone approach:** Use `r5py` or `OpenTripPlanner` to compute actual 45-min reachable jobs from each station using the real MBTA network and LODES destination data
2. **Gravity decay over network distance:** Apply a distance-decay function to all tracts weighted by network travel time from each station
3. **Honest reframing:** If computational resources prevent full routing, reframe as "wait-time opportunity cost" (seconds of potential travel time lost), drop the jobs translation entirely, and acknowledge it as a limitation

---

### 🟠 MAJOR-1: Clustered Standard Errors With Only 6 Clusters

**The problem:** You cluster SEs by `line_clean`. There are approximately 5–6 MBTA rapid-transit lines. Cluster-robust standard errors require **G ≥ 30–50 clusters** for valid asymptotic inference (Cameron & Miller 2015). With G ≈ 6, standard errors are severely downward biased, and all your p-values (including p < 0.001 for the interaction term) are unreliable.

**Fix before writing:** Options in order of preference:
1. Cluster at a finer level: by corridor segment, or by station-group (stations sharing a terminal)
2. Use wild cluster bootstrap (Roodman et al. 2019) which is valid with few clusters
3. Drop clustering entirely and use heteroskedasticity-robust (HC3) SEs — at least this is honest about its assumptions
4. Flag this explicitly as a limitation and report both clustered and robust SEs

---

### 🟠 MAJOR-2: Negative Poverty Rate Values From Corrupted ACS Data

**The problem:** The ACS uses sentinel values like `-666666666` to flag suppressed or missing median income data. Your transformation `poverty_rate = 1 / (median_income/10,000 + 1)` applied to these sentinel values produces **negative poverty rates** (confirmed: `place-amory`, `poverty_rate = -0.000015`). These nonsensical values corrupt the regression estimates.

**Fix before writing:** Before computing `poverty_rate`, filter `median_income > 0`. Replace missing-income stations with the tract median from a broader ACS pull or the MA statewide average. Document in Methods exactly how many stations were affected and how you handled them.

---

### 🟠 MAJOR-3: Selection Bias From the 7200s Headway Cap

**The problem:** Filtering `headway_trunk_seconds ≤ 7,200` truncates the right tail of the headway distribution. Variance is highly sensitive to outliers; removing large values systematically suppresses variance at stations with the most severe service disruptions. If catastrophic delays are correlated with poverty (which is the hypothesis), this filter mechanically attenuates the equity signal you are trying to detect.

**Fix before writing:** Justify the 7200s cap empirically. Show the fraction of observations removed at each station, and whether removal rates correlate with poverty. Run the main analysis with caps at 3600s, 7200s, and no cap as a robustness check. If results are sensitive to the threshold, that is a finding that must be disclosed.

---

### 🟡 MINOR-1: Counterfactual Circularity

**The problem:** In `src/14-counterfactual.py`, the counterfactual is computed by running the regression model on modified inputs. But since the regression is just a polynomial approximation of an algebraic identity, the counterfactual is more accurately (and simply) computed as:
```python
cf_accessibility_loss = 0.42 × cf_std_hw
```
Using the regression introduces approximation error and circular reasoning for no benefit.

**Fix:** Compute Scenario 1 counterfactuals directly via the algebraic identity, not via the regression. Acknowledge this in the Counterfactual Methods paragraph.

---

## SECTION 2 — ADVERSARIAL CRITIC REVIEW
*Source: Adversarial Critic subagent | Verdict: Reject*

*The following five items are classified as fatal-level by the adversarial reviewer. Items 1 and 3 overlap with the Methodology Audit above. Items 4 and 5 are distinct and not captured elsewhere.*

---

### 🔴 FATAL-4: The Counterfactual Penalizes 50% of the Intervention Targets

**Exact finding from code:** Of 26 Q4 (high-poverty) stations, **13 see increased accessibility loss** under the "reliability improvement" counterfactual. The paper describes this as a "model artifact" and recommends ignoring those stations.

**Why this is a rejection-level issue:** A policy simulation where the treatment worsens outcomes for half the treatment group is not a coherent policy recommendation — it is evidence that the model is misspecified. Dismissing this as a "model-boundary artifact" and then proceeding to recommend targeted interventions anyway is circular: you are selecting a subset of the intervention group that your model predicts will benefit, then recommending that subset as the intervention target. This is post-hoc cherry-picking under a veneer of simulation rigor.

**Fix before writing:** Either (a) drop the counterfactual entirely and frame it as exploratory; (b) use the algebraic identity to compute true counterfactuals that don't produce the artifact; or (c) acknowledge explicitly and prominently that the counterfactual identifies *necessary but not sufficient* conditions (high variance + high poverty) rather than prescribing universal targeting.

---

### 🔴 FATAL-5: Policy Recommendation Contradicts the Paper's Own Mechanism Finding

**The logical contradiction:**
- Section 3.3 (Penalty Rate Analysis) concludes: *"the equity gap is structural (infrequent scheduled service) rather than operational (uniquely bad reliability in poor areas)"*
- Section 3.5 / Conclusion recommends: *"direct reliability investments toward 10 priority stations"*

If the evidence shows the inequity is caused by low scheduled frequency, the policy-consistent recommendation is to **increase scheduled frequency**. Recommending reliability investments as the fix for a frequency-gap problem is like prescribing antibiotics for a vitamin deficiency because the patient also has a cold.

**This contradiction will appear in every reviewer's report.** It must be resolved before any writing begins. Options:
1. Walk back the mechanism claim: don't conclude the gap is "structural not operational" — say both are present
2. Change the policy recommendation: lead with frequency improvements, frame reliability as a complementary intervention
3. Add a subsection explaining why reliability is the *tractable* lever even if frequency is the *root cause* (e.g., budget constraints, implementation timelines)

---

## SECTION 3 — LITERATURE & CITATION REVIEW
*Source: Literature & Citation Reviewer subagent*

---

### 🔴 INVALID CITATION: Stoll et al., 2021 — Likely Hallucinated

**Finding:** No recognized 2021 Stoll et al. paper on transit frequency gaps was found. Michael Stoll's work is primarily on job sprawl and spatial mismatch (e.g., 2010). The citation appears to be either hallucinated or severely misattributed.

**Fix:** Remove this citation immediately. Possible intended reference: Berrebi et al. (2021) or a TransitCenter report on MBTA bus frequency equity. Do not include this citation in the full paper without verifying a DOI.

---

### 🟠 MISCHARACTERIZED CITATION: Farber et al., 2014

**Finding:** Farber (2014) — *"Assessing social equity in distance based transit fares using a model of travel behavior"* — addresses **fare equity**, not frequency gaps. Using this citation to support the claim that literature "documents persistent frequency gaps" is a mischaracterization.

**Fix:** Replace with citations that specifically address frequency equity. Candidates:
- Grengs (2010) — spatial mismatch and transit access
- Manaugh & El-Geneidy (2012) — measuring transit accessibility by income
- Pereira et al. (2019) — distributional effects of transport accessibility
- Rowangould et al. (2016) — identifying transit-dependent populations

---

### 🟠 OVERSTATED NOVELTY: "Reliability-Adjusted Accessibility" Is Established Literature

**Finding:** The framing of GTFS-RT–based reliability-adjusted accessibility as a novel contribution is not accurate. The literature on "realizable accessibility" and "accessibility unreliability" using GTFS-RT is already active:
- Wessel & Farber (2019) discuss temporal variability in transit accessibility
- Geurs & van Wee (2004) framework already accommodates reliability
- Several recent papers (2020–2025) use GTFS-RT to measure the gap between scheduled and experienced accessibility

**Fix before writing:** The novelty claim should be narrowed to something defensible: *"We are among the first to apply a reliability-adjusted accessibility framework specifically to the MBTA's 2024 GTFS-RT archive and cross-reference it with ACS poverty data at the station level."* That is a modest but valid contribution. Do not claim the framework itself is novel.

---

### 🟠 CONCEPTUAL ERROR: Reliability and Frequency Are Not "Orthogonal"

**Finding:** The paper's claim that reliability and frequency are "orthogonal equity mechanisms" is contradicted by transit operations literature. In high-frequency systems, reliability is typically measured as **headway regularity** (even vehicle spacing), which is directly determined by operating frequency. Transit agencies routinely face trade-offs between the two: adding schedule slack improves reliability but requires longer headways. Calling them orthogonal misrepresents how transit systems work.

**Fix before writing:** Replace "orthogonal" with "analytically separable" or "mechanistically distinct," and add a footnote acknowledging the operational trade-offs. The point you are making (that the equity gap appears in the absolute penalty, not the rate) is valid — it just needs more careful framing.

---

## SECTION 4 — MAJOR REVISION BENCHMARKS

The following must be resolved before the paper is submitted anywhere. They are presented as explicit pass/fail criteria:

| # | Benchmark | Status | Required Action |
|---|-----------|--------|-----------------|
| **MR-1** | DV tautology disclosed and addressed | ❌ Fail | Reframe regression as descriptive; caveat R² explicitly |
| **MR-2** | Jobs metric uses spatial network, not own-tract | ❌ Fail | Replace with isochrone routing OR drop and reframe as "wait-time cost" |
| **MR-3** | Clustered SEs with G≥30 OR wild bootstrap | ❌ Fail | Use HC3 SEs or wild cluster bootstrap; report both |
| **MR-4** | ACS missing data sentinels removed from poverty proxy | ❌ Fail | Filter median_income > 0; document N affected |
| **MR-5** | Stoll 2021 citation verified or removed | ❌ Fail | Remove until DOI confirmed |
| **MR-6** | Farber 2014 replaced with on-point frequency equity citation | ❌ Fail | Replace with Grengs/Pereira/Rowangould |
| **MR-7** | Policy recommendation consistent with mechanism finding | ❌ Fail | Fix frequency vs. reliability contradiction |
| **MR-8** | Counterfactual 50%-failure disclosed and addressed | ❌ Fail | Reframe as exploratory or use algebraic identity |
| **MR-9** | 7200s cap robustness check documented | ⚠️ Partial | Add 3600s and uncapped sensitivity runs |
| **MR-10** | Novelty claim narrowed to defensible scope | ⚠️ Partial | Acknowledge GTFS-RT realizable accessibility literature |

---

## SECTION 5 — WRITING ISSUES TO STAY CONSCIOUS OF

These are not fixes you need to make to the current code, but issues to keep front-of-mind when drafting the full manuscript:

1. **Never use R² to headline a section.** Given the tautology, any reviewer who checks the math will dismiss the entire paper. Lead with substantive findings, not model fit statistics.

2. **Separate descriptive from inferential language.** Every sentence that says "indicates," "reveals," or "demonstrates" should be audited. For descriptive analysis, use "suggests," "is consistent with," or "is associated with."

3. **The interaction term is the paper's centerpiece — protect it.** The finding that high-poverty stations face a steeper variance-penalty curve is potentially real and interesting, but it needs to survive the tautology critique. If you reframe the DV (see MR-1), rerun the regression and verify the interaction persists.

4. **Do not hide the 13/26 counterfactual failure.** Burying it as a "model-boundary artifact" in a footnote will not survive review. It needs a dedicated paragraph explaining the mechanism and why the priority-station recommendation is still valid despite it.

5. **The "orthogonal mechanisms" framing will get you desk-rejected at TRB.** Any transport editor who knows operations will flag it. Soften to "analytically separable" before writing the Introduction.

6. **Limitations section must be front-loaded, not buried.** The conservative jobs proxy, the 6-cluster SE problem, and the tautological DV cannot appear only in a paragraph near the end. Journal reviewers expect limitations disclosure proportional to the size of the claims.

7. **The policy section needs epistemic humility.** "We recommend directing reliability investments toward 10 stations" is too strong for a descriptive analysis of 112 data points. Reframe as "Our analysis identifies 10 stations as *candidate* priority nodes warranting targeted operational review" — then recommend a follow-up study or pilot program.

---

## WHAT IS SALVAGEABLE

Despite the above, this is not a throwaway project. The following elements are genuinely worth developing:

- **The Ashmont anomaly investigation** (Scripts 08–09) is rigorous and well-documented
- **The penalty rate finding** (that CV is flat across poverty) is a real, interesting, counterintuitive result
- **The passenger-weighted variance framework** is novel enough with the right citations
- **The data pipeline** (LAMP cache + ACS + LODES) is a genuine empirical contribution
- **The spatial targeting idea** (not all Q4 stations benefit equally) is a publishable observation if framed correctly

The right framing for this paper is a **descriptive/diagnostic study** that characterizes the distribution of headway reliability across the MBTA network and its relationship to neighborhood socioeconomics — not a causal inference paper making policy prescriptions. That is a publishable TRB methodological note or a working paper for MBTA/MassDOT. Overclaiming will kill it; honest scoping will get it placed.

---

*Report compiled from: Methodology Auditor (subagent df6c1786), Adversarial Critic (subagent 02c71151), Literature Reviewer (subagent 19f31e38)*
*Generated: 2026-07-26*
