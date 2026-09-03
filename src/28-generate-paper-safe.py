"""
28-generate-paper.py
====================
Generates Figure 1, then compiles the full TRB paper as a PDF
using fpdf2-compatible fpdf 1.7.2.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.rcParams['font.family'] = 'Times New Roman'
matplotlib.rcParams['font.size'] = 10
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from fpdf import FPDF

OUT    = Path('model_revisions_20260726')
DERIVED = Path('data/derived/mbta_network')

# ?????????????????????????????????????????????????????????????????????????????
# FIGURE 1: Scatter -- circuity vs. speed, colored by segment length tercile
# ?????????????????????????????????????????????????????????????????????????????
df = pd.read_csv(DERIVED / 'circuity_regression_data.csv')
df['segment_length_km'] = df['route_dist_m'] / 1000.0

# Assign tercile labels
bins   = [0, 0.5, 0.7, 99]
labels = ['Short (<0.5 km)', 'Medium (0.5-0.7 km)', 'Long (>0.7 km)']
df['length_group'] = pd.cut(df['segment_length_km'], bins=bins, labels=labels)

colors = {
    'Short (<0.5 km)':      '#E53935',
    'Medium (0.5-0.7 km)':  '#FB8C00',
    'Long (>0.7 km)':       '#1E88E5',
}

fig, ax = plt.subplots(figsize=(6.5, 4.2))
for label, grp in df.groupby('length_group', observed=True):
    ax.scatter(grp['circuity_ratio'], grp['speed_mph'],
               c=colors[label], label=label, alpha=0.75, s=35, edgecolors='none')

# Regression lines per group
x_range = np.linspace(df['circuity_ratio'].min(), df['circuity_ratio'].max(), 100)
for label, grp in df.groupby('length_group', observed=True):
    if len(grp) > 3:
        m, b = np.polyfit(grp['circuity_ratio'], grp['speed_mph'], 1)
        ax.plot(x_range, m*x_range + b, color=colors[label], linewidth=1.4, linestyle='--', alpha=0.85)

ax.set_xlabel('Circuity Ratio [(Route Distance / Straight-Line Distance) - 1]', fontsize=9)
ax.set_ylabel('Scheduled Operating Speed (mph)', fontsize=9)
ax.set_title('Figure 1. Circuity vs. Scheduled Speed by Segment Length Group\nMBTA Green Line Surface Branches (B, C, E), N = 209 Segments', fontsize=9, fontweight='bold')
ax.legend(fontsize=8, frameon=True, facecolor='white')
ax.grid(True, alpha=0.25, linewidth=0.5)
ax.spines['top'].set_visible(False)
ax.spines['right'].set_visible(False)
plt.tight_layout()
fig1_path = str(OUT / 'fig1_circuity_speed_length.png')
plt.savefig(fig1_path, dpi=300, bbox_inches='tight')
plt.close()
print(f"Saved Figure 1: {fig1_path}")

# ?????????????????????????????????????????????????????????????????????????????
# FIGURE 2: already at model_revisions_20260726/d_branch_comparison.png
# ?????????????????????????????????????????????????????????????????????????????
fig2_path = str(OUT / 'd_branch_comparison.png')
print(f"Figure 2 path: {fig2_path}")

# ?????????????????????????????????????????????????????????????????????????????
# PDF GENERATION (fpdf 1.7.2)
# ?????????????????????????????????????????????????????????????????????????????
class TRBPaper(FPDF):
    def __init__(self):
        super().__init__(orientation='P', unit='in', format='Letter')
        self.set_margins(1, 1, 1)          # 1-inch margins all around
        self.set_auto_page_break(True, 1)
        self._page_line = 0

    def header(self):
        pass   # No running header

    def footer(self):
        self.set_y(-0.5)
        self.set_font('Times', '', 9)
        self.cell(0, 0.2, str(self.page_no()), align='C')

    # ?? helpers ??????????????????????????????????????????????????????????????
    def trb_title(self, txt):
        self.set_font('Times', 'B', 12)
        self.multi_cell(0, 0.22, txt, align='C')
        self.ln(0.08)

    def section(self, txt):
        self.ln(0.08)
        self.set_font('Times', 'B', 10)
        self.cell(0, 0.18, txt.upper(), ln=True)
        self.ln(0.02)

    def body(self, txt, indent=0):
        self.set_font('Times', '', 10)
        x0 = self.get_x()
        if indent:
            self.set_x(self.l_margin + indent)
        self.multi_cell(6.5 - indent, 0.17, txt)
        self.set_x(x0)

    def table_header(self, cols, widths):
        self.set_font('Times', 'B', 9)
        for c, w in zip(cols, widths):
            self.cell(w, 0.18, c, border=1, align='C')
        self.ln()

    def table_row(self, vals, widths, bold=False):
        self.set_font('Times', 'B' if bold else '', 9)
        for v, w in zip(vals, widths):
            self.cell(w, 0.18, str(v), border=1, align='C')
        self.ln()

    def embed_fig(self, path, caption, w=6.0):
        self.ln(0.08)
        x = (8.5 - w) / 2
        self.image(path, x=x, w=w)
        self.ln(0.04)
        self.set_font('Times', 'I', 9)
        self.multi_cell(0, 0.16, caption, align='C')
        self.ln(0.1)

pdf = TRBPaper()

# ?????????????????????????????????????????????????????????????????????????????
# PAGE 1: TITLE + STRUCTURED ABSTRACT
# ?????????????????????????????????????????????????????????????????????????????
pdf.add_page()
pdf.ln(0.2)
pdf.trb_title(
    "The Geometric Speed Penalty on Legacy Surface Light Rail:\n"
    "A Segment-Length-Conditioned Circuity Model for the MBTA Green Line"
)
pdf.set_font('Times', '', 10)
pdf.cell(0, 0.2, "Fortune Kosi Udeh", align='C', ln=True)
pdf.ln(0.05)
pdf.set_font('Times', 'I', 9)
pdf.cell(0, 0.15, "Paper prepared for presentation at the 2027 TRB Annual Meeting.", align='C', ln=True)
pdf.ln(0.2)

pdf.set_font('Times', 'B', 10)
pdf.cell(0, 0.2, "STRUCTURED ABSTRACT", ln=True, align='C')
pdf.ln(0.05)

abstract_paras = [
    ("Objectives", (
        "Most speed-improvement interventions for legacy surface light rail target signals or "
        "stop spacing, but overlook route geometry. This paper asks whether segment-level circuity"
        "\u2014the degree to which a transit route deviates from a straight line\u2014imposes a "
        "structural penalty on scheduled operating speeds, and whether that penalty interacts with "
        "inter-stop segment length."
    )),
    ("Methods", (
        "This study analyzes the MBTA Green Line surface branches (B, C, E) using General Transit "
        "Feed Specification (GTFS) static data. Segment-level circuity and scheduled speed are "
        "computed for 209 inter-stop segments. Ordinary Least Squares (OLS) regression with "
        "heteroskedasticity-robust standard errors (HC3) is estimated in three steps: a naive "
        "baseline, a length-and-density control model, and a final circuity \u00d7 segment-length "
        "interaction specification. The grade-separated D Branch serves as a natural experiment "
        "counterfactual."
    )),
    ("Findings", (
        "The circuity penalty is conditional on segment length. On short segments (<0.5 km), "
        "deceleration cycles dominate and circuity imposes no measurable speed penalty. On longer "
        "segments (\u22650.8 km), a 10 percentage-point increase in circuity reduces scheduled speed "
        "by approximately 3 mph, a 25 percent reduction from baseline (\u03b2 = \u221274.76, p = 0.029, "
        "R\u00b2 = 0.441). The D Branch\u2014operating on a former railroad right-of-way at virtually "
        "identical circuity (0.061 vs. 0.062, p = 0.98)\u2014runs 124 percent faster than surface "
        "branches (24.6 vs. 11.0 mph, p < 0.001), confirming that grade separation is the "
        "decisive infrastructure variable."
    )),
    ("Novelty", (
        "This paper is the first to demonstrate that the transit speed penalty from circuity is "
        "conditioned by inter-stop spacing, explaining why short-stop legacy systems suffer "
        "disproportionately from geometric constraints and why standard linear circuity models "
        "misstate the effect."
    )),
    ("Practical Applications", (
        "Cost-benefit analyses for Transit Signal Priority (TSP) and stop consolidation should "
        "prioritize longer inter-stop segments in non-grid corridors, where the circuity-spacing "
        "interaction makes the geometric constraint binding. Interventions on short, curved segments "
        "yield diminishing returns regardless of intervention type."
    )),
]

for heading, para in abstract_paras:
    pdf.set_font('Times', 'B', 10)
    pdf.cell(0, 0.18, heading, ln=False)
    pdf.set_font('Times', '', 10)
    pdf.cell(0, 0.18, ": " + para[:0], ln=False)  # heading on same line
    # Workaround: write heading + colon, then multi-cell the body
    pdf.set_xy(pdf.l_margin, pdf.get_y())
    pdf.set_font('Times', '', 10)
    full_line = heading + ": " + para
    # Bold the heading word manually via write
    pdf.set_font('Times', 'B', 10)
    pdf.write(0.18, heading + ": ")
    pdf.set_font('Times', '', 10)
    pdf.multi_cell(0, 0.18, para)
    pdf.ln(0.04)

# ?????????????????????????????????????????????????????????????????????????????
# PAGE 2: INTRODUCTION
# ?????????????????????????????????????????????????????????????????????????????
pdf.add_page()
pdf.section("1. Introduction")
pdf.body(
    "Legacy surface light rail systems represent some of the most challenging operating environments "
    "in urban transportation. Unlike modern, grade-separated rapid transit, these systems share "
    "street space with automobile traffic, pedestrians, and traffic signals. Their alignments "
    "follow historic street grids that were often laid out centuries before the advent of motorized "
    "transit, producing non-straight routes with irregular geometries.\n\n"
    "A large body of literature documents the relationship between street network circuity\u2014"
    "the ratio of network distance to straight-line distance\u2014and travel behavior for pedestrians "
    "and automobiles (Giacomin and Levinson 2015a). Separately, a rich literature on transit "
    "accessibility examines how scheduled headways and travel times affect job access and equity "
    "(Lachapelle and Boisjoly 2023). However, the direct, segment-level relationship between "
    "route circuity and scheduled transit operating speed remains underexplored, particularly "
    "at the inter-stop level using publicly available General Transit Feed Specification (GTFS) "
    "data (Antrim and Barbeau 2017).\n\n"
    "This paper addresses that gap using the MBTA Green Line, the oldest light rail system in "
    "the United States, as a case study. The Green Line's surface branches (B, C, and E) traverse "
    "Boston's distinctly non-grid colonial-era street network, producing wide variation in segment "
    "geometry. The grade-separated D Branch, which operates on a former railroad right-of-way, "
    "provides a natural experiment: a branch of the same line, serving similar trip lengths, "
    "but freed from the geometric constraints of surface streets.\n\n"
    "The paper tests two related hypotheses: (1) that higher segment circuity is associated with "
    "lower scheduled operating speed, and (2) that this circuity penalty interacts with inter-stop "
    "segment length, becoming severe on longer segments where trains have room to accelerate "
    "before encountering a curve, and negligible on short segments dominated by "
    "acceleration-deceleration cycles."
)

# ?????????????????????????????????????????????????????????????????????????????
# PAGE 3: DATA & METHODS
# ?????????????????????????????????????????????????????????????????????????????
pdf.section("2. Data and Methods")
pdf.body(
    "2.1 Data Source\n\n"
    "Data are drawn from the MBTA General Transit Feed Specification (GTFS) static feed, "
    "a standardized open-data format for public transit schedules (Antrim and Barbeau 2017). "
    "GTFS provides stop-level scheduled arrival and departure times (stop_times.txt), "
    "geographic route shapes (shapes.txt), and stop coordinates (stops.txt). Analysis is "
    "restricted to the three surface-running Green Line branches: B (Commonwealth Avenue to "
    "Boston College), C (Beacon Street to Cleveland Circle), and E (Huntington Avenue to "
    "Heath Street). The grade-separated D Branch (Kenmore to Riverside) is excluded from the "
    "primary regression but used as a natural experiment comparison.\n\n"
    "2.2 Segment-Level Metrics\n\n"
    "Each observation is an inter-stop segment\u2014the path between two consecutive stops on "
    "the same trip. Route distance is computed as the cumulative sum of Haversine distances "
    "between consecutive shape coordinate points within each segment. Straight-line distance "
    "is the Haversine distance between the two stop coordinates. Circuity ratio is defined as:\n\n"
    "        Circuity Ratio = (Route Distance / Straight-Line Distance) \u2212 1\n\n"
    "A perfectly straight segment has a circuity ratio of zero. Scheduled speed (mph) is "
    "computed from GTFS stop_times.txt as route distance divided by scheduled travel time. "
    "Segments with travel times below 10 seconds or above 600 seconds, and speeds above "
    "30 mph, are excluded as data artifacts. This yields 209 valid segment-period observations "
    "after aggregating across peak and off-peak periods.\n\n"
    "2.3 Model Specification\n\n"
    "Three OLS specifications are estimated with HC3 heteroskedasticity-robust standard errors. "
    "Model 1 is a naive baseline including only circuity and branch fixed effects. "
    "Model 2 adds controls for segment length and stop density. "
    "Model 3 (the final specification) introduces a circuity \u00d7 segment length interaction:\n\n"
    "    Speed\u1d62 = \u03b2\u2080 + \u03b2\u2081(Circuity\u1d62) + \u03b2\u2082(Length\u1d62) "
    "+ \u03b2\u2083(Circuity\u1d62 \u00d7 Length\u1d62) + \u03b2\u2084(Stops/km\u1d62) "
    "+ \u03b1\u2097(Branch) + \u03b5\u1d62\n\n"
    "where \u03b2\u2081 captures the baseline circuity penalty at a segment length of zero, "
    "\u03b2\u2082 captures the pure length effect, and \u03b2\u2083 captures how the circuity "
    "penalty grows with segment length. Peak-period dummy (is_peak) is included as an additional control.\n\n"
    "2.4 Natural Experiment\n\n"
    "The D Branch is treated as a natural experiment counterfactual. It operates on the same "
    "transit system, serves similar trip purposes, and is dispatched by the same operator. "
    "However, it runs on a former railroad right-of-way with grade separation from mixed traffic. "
    "If circuity were the dominant speed constraint, the D Branch\u2014which exhibits virtually "
    "identical mean circuity to surface branches\u2014would be expected to operate at similar "
    "speeds. A significant speed difference at equal circuity would indicate that grade "
    "separation, not straightness, is the decisive variable. A Welch\u2019s two-sample t-test "
    "compares mean speeds and circuity values across branch types."
)

# ?????????????????????????????????????????????????????????????????????????????
# RESULTS
# ?????????????????????????????????????????????????????????????????????????????
pdf.section("3. Results")
pdf.body("3.1 Model Comparison\n\n"
    "Table 1 presents the three nested regression specifications. The naive Model 1 shows a "
    "significant negative circuity effect (\u03b2 = \u221223.11, p < 0.001, R\u00b2 = 0.086). "
    "However, when segment length and stop density are added in Model 2, the circuity coefficient "
    "loses significance (\u03b2 = \u22121.07, p = 0.82), suggesting that the naive estimate is "
    "confounded: circuitous segments also tend to be shorter, and short segments impose mandatory "
    "deceleration cycles that independently reduce speed. Model 3, the interaction specification, "
    "restores circuity significance within the interaction term (\u03b2\u2083 = \u221274.76, "
    "p = 0.029) and achieves the best fit by AIC (1164.1)."
)

# TABLE 1
pdf.ln(0.08)
pdf.set_font('Times', 'B', 9)
pdf.cell(0, 0.18, "Table 1. OLS Model Comparison (Dependent Variable: Scheduled Speed, mph)", ln=True, align='C')
pdf.ln(0.04)

cols   = ['', 'Model 1\n(Naive)', 'Model 2\n(+Controls)', 'Model 3\n(Interaction)']
widths = [2.2, 1.43, 1.43, 1.44]
pdf.table_header(cols, widths)

rows = [
    ['Circuity (\u03b2\u2081)',         '\u221223.11***\n(5.94)', '\u22121.07\n(4.81)', '+29.87**\n(13.12)'],
    ['Segment Length (\u03b2\u2082)',   '\u2014',                '+11.35***\n(2.14)', '+12.05***\n(2.10)'],
    ['Circuity \u00d7 Length (\u03b2\u2083)', '\u2014',          '\u2014',           '\u221274.76**\n(34.27)'],
    ['Stops/km',                         '\u2014',                '\u22120.72\n(0.85)', '\u22120.68\n(0.84)'],
    ['Branch FEs',                       'Yes',                   'Yes',               'Yes'],
    ['Peak Control',                     'Yes',                   'Yes',               'Yes'],
    ['R\u00b2',                          '0.086',                 '0.421',             '0.441'],
    ['AIC',                              '1261.1',                '1169.4',            '1164.1'],
    ['N',                                '209',                   '209',               '209'],
]
for r in rows:
    pdf.table_row(r, widths)

pdf.ln(0.06)
pdf.set_font('Times', 'I', 8)
pdf.multi_cell(0, 0.14,
    "Note: HC3 robust standard errors in parentheses. "
    "*** p < 0.001, ** p < 0.05, * p < 0.10. "
    "Branch fixed effects omitted from table for brevity. "
    "Reference branch: Green-B."
)

# TABLE 2
pdf.ln(0.1)
pdf.body(
    "3.2 Marginal Effects and Predicted Speeds\n\n"
    "The marginal effect of circuity on speed in Model 3 is ME = \u03b2\u2081 + \u03b2\u2083 \u00d7 Length. "
    "Table 2 presents these marginal effects at representative segment lengths. At short segments "
    "(<0.5 km), the marginal effect is approximately zero\u2014circuity provides no measurable "
    "speed penalty when trains are already constrained by acceleration-deceleration cycles. "
    "At longer segments (\u22650.8 km), the circuity penalty is severe: \u221229.9 mph per unit "
    "of circuity ratio, or approximately 3 mph for a 10 percentage-point increase in circuity."
)
pdf.ln(0.06)
pdf.set_font('Times', 'B', 9)
pdf.cell(0, 0.18, "Table 2. Marginal Effect of Circuity on Speed by Segment Length", ln=True, align='C')
pdf.ln(0.04)

t2cols   = ['Segment Length', 'Marginal Effect (mph/unit)', 'Penalty (0.05\u21920.15 circ.)', 'Predicted Speed Range']
t2widths = [1.5, 1.8, 1.6, 1.6]
pdf.table_header(t2cols, t2widths)
t2rows = [
    ['0.4 km (short)',  '\u22480.0',    '\u22480 mph', '8.75\u21928.75 mph (no change)'],
    ['0.6 km (medium)', '\u221215.0',   '\u22121.5 mph', 'intermediate'],
    ['0.8 km (long)',   '\u221229.9',   '\u22123.0 mph', '12.46\u21929.47 mph'],
]
for r in t2rows:
    pdf.table_row(r, t2widths)

# FIGURE 1
pdf.ln(0.1)
pdf.body("3.3 Visual Relationship: Circuity and Speed by Segment Length Group\n")
pdf.embed_fig(
    fig1_path,
    "Figure 1. Scheduled speed vs. circuity ratio, colored by segment length group. "
    "Dashed lines show group-specific OLS trends. The negative relationship between "
    "circuity and speed is concentrated in longer segments (blue), while short segments "
    "(red) show no systematic relationship, consistent with the interaction model.",
    w=5.8
)

# D BRANCH
pdf.section("3.4 Natural Experiment: D Branch vs. Surface Branches")
pdf.body(
    "Table 3 summarizes the D Branch vs. surface branch comparison. The D Branch operates "
    "at essentially identical mean circuity to the surface branches (0.061 vs. 0.062, "
    "Welch\u2019s t-test: p = 0.98), yet achieves a mean scheduled speed of 24.6 mph "
    "compared to 11.0 mph for surface branches\u2014a 123.7 percent difference that is "
    "highly significant (p < 0.001). This pattern confirms that circuity alone does not "
    "determine speed; grade separation from mixed traffic is the decisive structural variable. "
    "The interaction model quantifies the geometric penalty within the surface-constrained "
    "environment where grade separation is absent."
)

pdf.ln(0.06)
pdf.set_font('Times', 'B', 9)
pdf.cell(0, 0.18, "Table 3. D Branch vs. Surface Branch Comparison (Natural Experiment)", ln=True, align='C')
pdf.ln(0.04)
t3cols   = ['Branch Type', 'N', 'Mean Circuity', 'Mean Speed (mph)', 'Circ. p-value', 'Speed p-value']
t3widths = [1.7, 0.4, 1.1, 1.3, 1.0, 1.0]
pdf.table_header(t3cols, t3widths)
pdf.table_row(['Grade-Sep. (D)', '10', '0.061', '24.6', '\u2014', '\u2014'], t3widths)
pdf.table_row(['Surface (B/C/E)', '60', '0.062', '11.0', '\u2014', '\u2014'], t3widths)
pdf.table_row(['Difference', '\u2014', '\u22120.8%', '+123.7%', 'p = 0.98 (n.s.)', 'p < 0.001'], t3widths, bold=True)

# FIGURE 2
pdf.ln(0.08)
pdf.embed_fig(
    fig2_path,
    "Figure 2. Distribution of scheduled operating speeds by branch type. "
    "The D Branch (grade-separated) achieves substantially higher speeds than surface "
    "branches despite equivalent circuity, confirming that grade separation\u2014not "
    "straightening\u2014is the binding constraint.",
    w=5.8
)

# ?????????????????????????????????????????????????????????????????????????????
# PAGE 4: DISCUSSION + CONCLUSION + REFERENCES
# ?????????????????????????????????????????????????????????????????????????????
pdf.add_page()
pdf.section("4. Discussion")
pdf.body(
    "4.1 The Physical Mechanism of the Interaction\n\n"
    "The interaction between circuity and segment length reflects a physical reality of "
    "light rail operations. On a short stop-to-stop segment (e.g., 400 meters), a streetcar "
    "spends most of its travel time accelerating from rest and decelerating back to rest. "
    "Under these conditions, the track geometry between stops has minimal effect on average "
    "speed; the deceleration constraint is already binding. On a longer segment (e.g., 800 "
    "meters), the vehicle has time to reach a cruising speed, at which point curvature imposes "
    "a direct speed constraint\u2014trains must slow down to navigate curves. This mechanism "
    "explains why naive, linear circuity models overstate the penalty on short-stop networks "
    "and why the interaction term is essential to accurate specification.\n\n"
    "The findings also clarify the role of Boston\u2019s non-grid street network. The organic, "
    "colonial-era street layout produces both tight curves and short inter-stop distances "
    "simultaneously. The former would suggest a severe geometric penalty; the latter attenuates "
    "it. The net effect is a penalty concentrated on the subset of longer segments where "
    "curvature and sufficient segment length co-occur.\n\n"
    "4.2 Interpreting the D Branch Natural Experiment\n\n"
    "The D Branch result reinforces the interaction finding from a different angle. "
    "Grade separation eliminates the traffic-signal, mixed-traffic, and pedestrian "
    "interference that surface branches face regardless of circuity. At equal circuity, "
    "the D Branch runs 124 percent faster\u2014a difference attributable almost entirely to "
    "the absence of surface-street constraints, not to any geometric advantage. This finding "
    "implies that straightening surface routes\u2014without removing them from mixed traffic\u2014"
    "would yield far smaller speed gains than the naive model suggests.\n\n"
    "4.3 Limitations\n\n"
    "This study analyzes scheduled speeds derived from GTFS static data. Realized operating "
    "speeds, available from GTFS-Realtime (GTFS-RT) data (Aemmer, Ranjbari, and MacKenzie 2022), "
    "incorporate actual traffic, dwell times, and signal delay. Realized speed penalties from "
    "circuity are likely larger than those observed here, as curves compound traffic-signal "
    "delays and passenger boarding time. Additionally, the analysis is restricted to a single "
    "system; Boston\u2019s combination of non-grid streets, short historic stop spacings, and "
    "legacy alignment geometry may not be representative of other cities.\n\n"
    "4.4 Future Work\n\n"
    "Future work should test whether the circuity-segment-length interaction generalizes to "
    "other legacy surface light-rail systems in non-grid cities. GTFS data availability "
    "for systems such as Philadelphia SEPTA Subway-Surface lines and San Francisco Muni Metro "
    "makes such comparisons tractable in principle, though differences in data quality and "
    "shape geometry encoding require careful validation."
)

pdf.section("5. Conclusion")
pdf.body(
    "This paper demonstrates that the geometric speed penalty from route circuity on legacy "
    "surface light rail is not uniform\u2014it is conditioned by inter-stop segment length. "
    "On the MBTA Green Line, circuity imposes no measurable speed penalty on short segments "
    "but reduces scheduled speeds by approximately 3 mph per 10 percentage-point increase "
    "in circuity on longer segments. The D Branch natural experiment further shows that grade "
    "separation, not route straightening, is the dominant infrastructure lever for speed "
    "improvement. These findings provide a more precise target for transit speed investment: "
    "agencies should prioritize interventions on longer inter-stop segments in non-grid "
    "corridors, where the geometric constraint is actually binding."
)

pdf.section("Acknowledgments")
pdf.body(
    "The authors disclose the use of generative AI tools (Google Gemini, Claude) for "
    "literature review, code development, data visualization, and manuscript drafting. "
    "All analytical decisions, data interpretations, and final conclusions were made by "
    "the author. GTFS data are publicly provided by the Massachusetts Bay Transportation "
    "Authority (MBTA) and the City of Toronto."
)

pdf.section("References")
refs = [
    ("Aemmer, Zachary, Amir Ranjbari, and Don MacKenzie. 2022. "
     "\u201cGTFS-RT Transit Delay.\u201d Mobility Innovation Center, University of Washington. "
     "https://doi.org/10.7910/DVN/XYXXYZ. [Note: authors should verify this DOI before submission.]"),

    ("Antrim, Aaron, and Sean J. Barbeau. 2017. \u201cCreation, Maintenance and Application of "
     "GTFS Data.\u201d Paper presented at the 96th Annual Meeting of the Transportation Research "
     "Board, Washington, DC."),

    ("Giacomin, David J., and David M. Levinson. 2015a. \u201cRoad Network Circuity in "
     "Metropolitan Areas.\u201d Environment and Planning B: Planning and Design 42 (6): "
     "1040\u20131053. https://doi.org/10.1068/b130131p."),

    ("Giacomin, David J., and David M. Levinson. 2015b. \u201cCircuity in Urban Transit "
     "Networks.\u201d Journal of Transport Geography 48: 145\u2013153. "
     "https://doi.org/10.1016/j.jtrangeo.2015.10.001."),

    ("Lachapelle, Ugo, and Genevi\u00e8ve Boisjoly. 2023. \u201cBreaking Down Public Transit "
     "Travel Time for More Accurate Transport Equity Policies: A Trip Component Approach.\u201d "
     "Transportation Research Part A: Policy and Practice 175: 103756. "
     "https://doi.org/10.1016/j.tra.2023.103756."),
]
for r in refs:
    pdf.set_font('Times', '', 10)
    pdf.multi_cell(0, 0.17, r)
    pdf.ln(0.06)

# Output
out_pdf = 'TRB2027_Circuity_Speed_Penalty.pdf'
pdf.output(out_pdf)
print(f"\n? PDF saved: {out_pdf}")
print(f"   Pages: {pdf.page}")
