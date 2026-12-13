import json
import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
RES = ROOT / "results"
FIG_DIR = BUILD / "manuscript/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

# Load all real JSON result artifacts
h1 = json.load(open(RES / "stage2_3_h1_results.json"))
h2 = json.load(open(RES / "stage4_5_h2_results.json"))
h3 = json.load(open(RES / "stage6_7_h3_results.json"))
depmap = json.load(open(RES / "depmap_opentargets_hub_validation.json"))
exp_a = json.load(open(RES / "expansion_pathb_hyperedge.json"))
exp_b = json.load(open(RES / "expansion_km_sensitivity.json"))
exp_c = json.load(open(RES / "expansion_stage7_utrome_tm.json"))

# =====================================================================
# FIGURE 5: KAPLAN-MEIER SURVIVAL CURVES (3 COHORTS) + DEPMAP CRISPR
# =====================================================================
fig, axes = plt.subplots(1, 4, figsize=(13.6, 3.3), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})

km_specs = [
    ("TCGA_LUAD_OOF", "A. TCGA-LUAD (5-Fold OOF)", "#0F4C81", "#D1495B"),
    ("GSE31210_LUAD", "B. External GSE31210 (LUAD)", "#0F4C81", "#D1495B"),
    ("GSE30219_LUAD", "C. External GSE30219 (LUAD)", "#0F4C81", "#D1495B"),
]

for ax, (key, title, col_lo, col_hi) in zip(axes[:3], km_specs):
    d = exp_b["km_curves"][key]
    t = np.array(d["time_years"])
    s_lo = np.array(d["surv_low"])
    s_hi = np.array(d["surv_high"])
    ax.step(t, s_lo, where="post", color=col_lo, lw=1.8, label=f"Low Risk (n={d['n_low']})")
    ax.step(t, s_hi, where="post", color=col_hi, lw=1.8, linestyle="--", label=f"High Risk (n={d['n_high']})")
    ax.fill_between(t, s_hi, s_lo, step="post", color="#E2E8F0", alpha=0.35)
    ax.set_title(title, pad=6)
    ax.set_xlabel("Overall Survival (Years)")
    ax.set_ylim(0.0, 1.04)
    ax.set_xlim(0.0, 10.0)
    ax.grid(alpha=0.22, linestyle=":")
    p_str = f"{d['logrank_p']:.2e}" if d["logrank_p"] < 0.001 else f"{d['logrank_p']:.4f}"
    ax.text(
        0.04, 0.08,
        f"n = {d['n_total']} ({d['n_events']} events)\nC-index = {d['c_index']:.3f}\nHR = {d['hr_high_vs_low']:.2f}\nLog-rank p = {p_str}",
        transform=ax.transAxes, fontsize=7.0,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#CBD5E1", alpha=0.92),
    )
    ax.legend(loc="upper right", frameon=True, framealpha=0.9)
axes[0].set_ylabel("Survival Probability")

# Panel D: DepMap CRISPR Chronos Essentiality + Open Targets Lung Score
ax_d = axes[3]
# Sort by median Chronos (most essential at top)
dm_rows = sorted([{"gene": k, **v} for k, v in depmap.items()], key=lambda x: x["depmap_lung_median_chronos"])
genes = [f"{r['gene']}†" if r.get("is_pan_essential") else r["gene"] for r in dm_rows]
chronos = [r["depmap_lung_median_chronos"] for r in dm_rows]
ot_scores = [r["opentargets_lung_score"] for r in dm_rows]
y_pos = np.arange(len(genes))
colors = ["#B91C1C" if c < -0.5 else ("#D97706" if o >= 0.1 else "#64748B") for c, o in zip(chronos, ot_scores)]

bars = ax_d.barh(y_pos, chronos, color=colors, height=0.62, edgecolor="#1E293B", linewidth=0.5)
ax_d.axvline(-0.5, color="#991B1B", linestyle="--", lw=1.1, label="Essentiality (-0.5)")
ax_d.axvline(0.0, color="#475569", linestyle="-", lw=0.8)
ax_d.set_yticks(y_pos)
ax_d.set_yticklabels(genes, fontweight="bold")
ax_d.invert_yaxis()
ax_d.set_xlabel("DepMap Chronos (136 Lung Lines)")
ax_d.set_title("D. DepMap CRISPR & Open Targets", pad=6)
ax_d.set_xlim(-2.35, 0.65)
ax_d.grid(axis="x", alpha=0.22, linestyle=":")
for i, (c, o) in enumerate(zip(chronos, ot_scores)):
    ha = "left" if c >= -0.35 else "right"
    x_txt = c + 0.04 if c >= -0.35 else c - 0.04
    txt_col = "white" if c < -0.9 else "#0F172A"
    if c < -0.9:
        ax_d.text(c + 0.06, i, f"{c:.2f} | OT={o:.2f}", va="center", ha="left", fontsize=6.6, color="white", fontweight="bold")
    else:
        ax_d.text(max(c, 0.0) + 0.04, i, f"OT={o:.2f}", va="center", ha="left", fontsize=6.6, color="#1E293B")
ax_d.legend(loc="lower left", fontsize=6.8, frameon=True)

plt.tight_layout(w_pad=1.2)
fig5_path = FIG_DIR / "fig5_km_depmap_validation.png"
plt.savefig(fig5_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved {fig5_path}")

# =====================================================================
# FIGURE 6: EXPANDED 200-TRANSCRIPT BETA PARETO FRONTIER + SEED Tm
# =====================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 3.6))

fr = exp_c["beta_frontier"]
betas = [r["beta"] for r in fr]
eff_all = [r["all_mean_eff"] for r in fr]
hits_all = [r["all_mean_7mer_hits"] for r in fr]
eff_luad = [r["luad_mean_eff"] for r in fr]
hits_luad = [r["luad_mean_7mer_hits"] for r in fr]
eff_lusc = [r["lusc_mean_eff"] for r in fr]
hits_lusc = [r["lusc_mean_7mer_hits"] for r in fr]

# Panel A: Pareto Frontier (7-mer Off-Target Hits in 200 Lung Transcripts vs Predicted Efficacy)
ax1.plot(hits_all, eff_all, "-o", color="#0F4C81", lw=2.2, ms=6.5, label="All 8 Hubs (Mean)")
ax1.plot(hits_luad, eff_luad, "--s", color="#0D9488", lw=1.4, ms=4.8, alpha=0.85, label="LUAD Top-5 Hubs")
ax1.plot(hits_lusc, eff_lusc, ":^", color="#D97706", lw=1.5, ms=5.0, alpha=0.85, label="LUSC Top-5 Hubs")

for r in fr:
    b = r["beta"]
    dx, dy = {0.0: (-1.4, 0.0038), 0.1: (1.1, -0.0045), 0.2: (1.2, -0.0038), 0.35: (1.1, -0.0018), 0.5: (1.0, -0.0042), 0.75: (0.9, -0.0025)}.get(b, (0.6, 0.002))
    weight = "bold" if b == 0.35 else "normal"
    col = "#B91C1C" if b == 0.35 else "#334155"
    if b == 0.35:
        ax1.scatter([r["all_mean_7mer_hits"]], [r["all_mean_eff"]], s=110, facecolors="none", edgecolors="#B91C1C", lw=1.8, zorder=5)
    ax1.annotate(f"β={b:.2f}", (r["all_mean_7mer_hits"], r["all_mean_eff"]), xytext=(r["all_mean_7mer_hits"] + dx, r["all_mean_eff"] + dy), fontsize=7.4, fontweight=weight, color=col)

ax1.set_xlabel("Mean 7-mer Off-Target Hits (200 GTEx Lung Transcripts)")
ax1.set_ylabel("Mean Predicted Knockdown Efficacy")
ax1.set_title("A. Efficacy vs. Lung Off-Target Pareto Frontier (447k nt)", pad=6)
ax1.grid(alpha=0.25, linestyle=":")
ax1.legend(loc="lower right", frameon=True)
ax1.set_xlim(2.5, 34.0)
ax1.set_ylim(0.71, 0.805)

# Panel B: Top-1 Designed Candidate per Hub (beta=0.35) Seed-Duplex Tm vs siDirect 2.0 21.5C Safety Threshold
top1 = sorted(exp_c["top1_per_hub_beta035_200bg"], key=lambda x: x["seed_tm_c"])
g_names = [r["gene"] for r in top1]
tms = [r["seed_tm_c"] for r in top1]
effs_t1 = [r["pred_eff"] for r in top1]
hits_t1 = [r["hits_7mer_200bg"] for r in top1]
yp = np.arange(len(g_names))
bcols = ["#0D9488" if t < 21.5 else "#DC2626" for t in tms]

ax2.barh(yp, tms, color=bcols, height=0.6, edgecolor="#1E293B", lw=0.5)
ax2.axvline(21.5, color="#B91C1C", linestyle="--", lw=1.4, label="siDirect 2.0 Limit (21.5 °C)")
ax2.set_yticks(yp)
ax2.set_yticklabels(g_names, fontweight="bold")
ax2.invert_yaxis()
ax2.set_xlabel("Antisense 7-nt Seed-Duplex Melting Temp $T_m$ (°C)")
ax2.set_title("B. Top-1 Hub Candidates ($\\beta=0.35$): Seed $T_m$ & Off-Target Hits", pad=6)
ax2.set_xlim(min(tms) - 3.5, 34.5)
ax2.grid(axis="x", alpha=0.25, linestyle=":")
for i, (tm, ef, ht) in enumerate(zip(tms, effs_t1, hits_t1)):
    x_pos = max(tm, 0.0) + 0.5
    hit_lbl = "1 hit" if ht == 1 else f"{ht} hits"
    ax2.text(x_pos, i, f"{tm:.1f}°C | Eff={ef:.2f} | {hit_lbl}", va="center", ha="left", fontsize=6.9, color="#0F172A")
ax2.legend(loc="upper right", fontsize=7.2, frameon=True)

plt.tight_layout(w_pad=1.6)
fig6_path = FIG_DIR / "fig6_beta_frontier_tm.png"
plt.savefig(fig6_path, dpi=300, bbox_inches="tight")
plt.close()
print(f"Saved {fig6_path}")

# =====================================================================
# UPDATE CANONICAL MACROS (main_numbers.tex) WITH EXPANSIONS A, B, C
# =====================================================================
macro_path = BUILD / "manuscript/main_numbers.tex"  # written by 06_generate_figures_and_macros.py
existing = macro_path.read_text()

# Compute exact percentage reductions for 200-transcript beta=0.35 vs beta=0.00
b0 = [r for r in fr if r["beta"] == 0.0][0]
b35 = [r for r in fr if r["beta"] == 0.35][0]
b75 = [r for r in fr if r["beta"] == 0.75][0]
red_7mer_35 = 100.0 * (b0["all_mean_7mer_hits"] - b35["all_mean_7mer_hits"]) / b0["all_mean_7mer_hits"]
red_roff_35 = 100.0 * (b0["all_mean_roff_raw"] - b35["all_mean_roff_raw"]) / b0["all_mean_roff_raw"]
diff_eff_35 = 100.0 * (b35["all_mean_eff"] - b0["all_mean_eff"])
red_7mer_75 = 100.0 * (b0["all_mean_7mer_hits"] - b75["all_mean_7mer_hits"]) / b0["all_mean_7mer_hits"]

def tex_sci(p, sig=2):
    """Format a p-value as LaTeX scientific notation, e.g. 1.62 \\times 10^{-4}.

    \\KmTcgaP and \\KmGeoTwoP used to be hardcoded here as literal strings while every
    macro around them was computed from exp_b. They matched the published run, so
    nothing was visibly wrong, but they could not track the data: re-deriving the
    network moved the TCGA log-rank p to 2.53e-05 and the GSE30219 p to 4.22e-03 while
    both macros kept printing the old values. A stale p-value is the worst kind of
    number to carry silently, so they are computed now.
    """
    p = float(p)
    if p <= 0:
        return "< 10^{-300}"
    exp = 0
    while p < 1.0:
        p *= 10.0
        exp -= 1
    while p >= 10.0:
        p /= 10.0
        exp += 1
    return f"{p:.{sig}f} \\times 10^{{{exp}}}"


extra_macros = f"""
% --- EXPANSION A: PATH B 4-MODEL & 3-WAY HYPEREDGE ---
\\newcommand{{\\HypPosCount}}{{{exp_a['n_hyperedges_pos']:,}}}
\\newcommand{{\\HypXgbAuc}}{{{exp_a['hyperedge_3way_5fold_cv']['XGBoost']['auroc_mean']:.4f}}}
\\newcommand{{\\HypXgbAupr}}{{{exp_a['hyperedge_3way_5fold_cv']['XGBoost']['aupr_mean']:.4f}}}
\\newcommand{{\\HypLgbAuc}}{{{exp_a['hyperedge_3way_5fold_cv']['LightGBM']['auroc_mean']:.4f}}}
\\newcommand{{\\HypLgbAupr}}{{{exp_a['hyperedge_3way_5fold_cv']['LightGBM']['aupr_mean']:.4f}}}
\\newcommand{{\\PairRfAuc}}{{{exp_a['pairwise_5fold_cv']['RandomForest']['auroc_mean']:.4f}}}
\\newcommand{{\\PairXgbAuc}}{{{exp_a['pairwise_5fold_cv']['XGBoost']['auroc_mean']:.4f}}}
\\newcommand{{\\PairLrAuc}}{{{exp_a['pairwise_5fold_cv']['LogisticRegression']['auroc_mean']:.4f}}}

% --- EXPANSION B: KM SURVIVAL & DEPMAP CRISPR ---
\\newcommand{{\\KmTcgaHr}}{{{exp_b['km_curves']['TCGA_LUAD_OOF']['hr_high_vs_low']:.2f}}}
\\newcommand{{\\KmTcgaP}}{{{tex_sci(exp_b['km_curves']['TCGA_LUAD_OOF']['logrank_p'])}}}
\\newcommand{{\\KmGeoOneHr}}{{{exp_b['km_curves']['GSE31210_LUAD']['hr_high_vs_low']:.2f}}}
\\newcommand{{\\KmGeoOneP}}{{{exp_b['km_curves']['GSE31210_LUAD']['logrank_p']:.4f}}}
\\newcommand{{\\KmGeoTwoN}}{{{exp_b['km_curves']['GSE30219_LUAD']['n_total']}}}
\\newcommand{{\\KmGeoTwoHr}}{{{exp_b['km_curves']['GSE30219_LUAD']['hr_high_vs_low']:.2f}}}
\\newcommand{{\\KmGeoTwoP}}{{{tex_sci(exp_b['km_curves']['GSE30219_LUAD']['logrank_p'])}}}
\\newcommand{{\\DepMapLungLines}}{{136}}

% --- EXPANSION C: 200-TRANSCRIPT GTEx LUNG BACKGROUND + siDirect 2.0 Tm ---
\\newcommand{{\\BgTransCount}}{{{exp_c['n_bg_transcripts']}}}
\\newcommand{{\\BgTotalNt}}{{{exp_c['total_bg_nt']:,}}}
% Counts the manuscript used to hardcode. The hub count changes whenever the network is
% re-derived, and the candidate count with it, so both are computed here instead.
\\newcommand{{\\NSiRNAUnique}}{{{exp_c['total_screened_candidates']:,}}}
\\newcommand{{\\NHubTranscripts}}{{{len(exp_c['top1_per_hub_beta035_200bg'])}}}
\\newcommand{{\\BetaZeroHits}}{{{b0['all_mean_7mer_hits']:.2f}}}
\\newcommand{{\\BetaThreeFiveHits}}{{{b35['all_mean_7mer_hits']:.2f}}}
\\newcommand{{\\BetaThreeFiveRedHits}}{{{red_7mer_35:.1f}\\%}}
\\newcommand{{\\BetaThreeFiveRedRoff}}{{{red_roff_35:.1f}\\%}}
\\newcommand{{\\BetaThreeFiveEffDiff}}{{{diff_eff_35:.2f}~pp}}
\\newcommand{{\\BetaThreeFiveTmSafe}}{{{b35['all_pct_tm_under_21_5']:.1f}\\%}}
\\newcommand{{\\BetaSevenFiveRedHits}}{{{red_7mer_75:.1f}\\%}}
"""

if "% --- EXPANSION A:" in existing:
    existing = existing.split("% --- EXPANSION A:")[0].rstrip() + "\n"
macro_path.write_text(existing + extra_macros)
print(f"Updated {macro_path} with Expansion A, B, C canonical macros.")
