import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
RES = ROOT / "results"
FIGS = BUILD / "figures"
FIGS.mkdir(parents=True, exist_ok=True)
MS = BUILD / "manuscript"
MS.mkdir(parents=True, exist_ok=True)

h1 = json.load(open(RES / "stage2_3_h1_results.json"))
h2 = json.load(open(RES / "stage4_5_h2_results.json"))
h3 = json.load(open(RES / "stage6_7_h3_results.json"))

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "figure.dpi": 300,
})

NAVY = "#1B365D"
TEAL = "#0D7377"
CORAL = "#C8553D"
SLATE = "#64748B"
GOLD = "#D97706"

# ── FIGURE 1: H1 Dual-Path Stoichiometry-Aware ceRNA Ablation (External GEO Replication vs. Stoichiometric Plausibility) ──
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
methods_short = ["Path A\n(DB Only)", "Path B\n(Graph LP)", "Naive Corr.\n(No Stoich.)", "Proposed\nFusion (Eq. 1-2)"]
colors = [SLATE, "#475569", CORAL, NAVY]

for ax, sub, ext_lbl in zip(axes, ["LUAD", "LUSC"], ["GSE31210 (n=226)", "GSE30219 (n=61)"]):
    sub_rows = [r for r in h1["h1_ablation"] if r["subtype"] == sub]
    rep = [r["ext_replication_pct"] for r in sub_rows]
    stoich = [r["stoich_plausible_pct"] for r in sub_rows]
    x = np.arange(len(methods_short))
    w = 0.36
    b1 = ax.bar(x - w / 2, rep, width=w, color=TEAL, label="External GEO Replication (%)")
    b2 = ax.bar(x + w / 2, stoich, width=w, color=NAVY, label="Stoich. + Neg. miRNA Plausibility (%)")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(methods_short, fontsize=8.5)
    ax.set_ylim(0, 96)
    ax.set_ylabel("Percentage of Top-250 Triplets (%)")
    ax.set_title(f"{sub}: External Validation on {ext_lbl}")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
axes[0].legend(frameon=False, loc="upper left", fontsize=8.2)
fig.tight_layout()
fig.savefig(FIGS / "fig1_h1_cerna_ablation.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ── FIGURE 2: H2 Multi-Objective Pareto Hub Prioritization (Survival C-index vs. GTEx Normal-Lung Safety) ──
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
m_short2 = ["Topo.\nHubs", "Diff.\nExpr.", "Survival\nCox Only", "Proposed\nPareto (Eq. 3)"]

# Panel A: LUAD & LUSC External GEO C-index & TCGA 5-fold CV C-index
luad_h2 = [r for r in h2["h2_ablation"] if r["subtype"] == "LUAD"]
x = np.arange(len(m_short2))
w = 0.36
b1 = axes[0].bar(x - w / 2, [r["tcga_5fold_cindex"] for r in luad_h2], width=w, color=SLATE, label="TCGA-LUAD 5-Fold CV C-index")
b2 = axes[0].bar(x + w / 2, [r["ext_mean_cindex"] for r in luad_h2], width=w, color=TEAL, label="External GEO Mean C-index")
for bar in list(b1) + list(b2):
    val = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.008, f"{val:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
axes[0].axhline(0.5, color="#94A3B8", linestyle=":", linewidth=1)
axes[0].set_xticks(x)
axes[0].set_xticklabels(m_short2, fontsize=8.5)
axes[0].set_ylim(0.45, 0.78)
axes[0].set_ylabel("Harrell's Concordance Index (C-index)")
axes[0].set_title("A. LUAD Prognostic Concordance (Leakage-Free)")
axes[0].legend(frameon=False, loc="upper left", fontsize=8.0)
axes[0].grid(axis="y", alpha=0.25, linestyle="--")

# Panel B: Normal-Lung Toxicity (GTEx v8 Median Normal-Lung TPM — Lower is Safer!) across LUAD & LUSC
lusc_h2 = [r for r in h2["h2_ablation"] if r["subtype"] == "LUSC"]
b3 = axes[1].bar(x - w / 2, [r["gtex_median_normal_tpm"] for r in luad_h2], width=w, color=NAVY, label="LUAD Top-15 Hubs (GTEx Normal Lung)")
b4 = axes[1].bar(x + w / 2, [r["gtex_median_normal_tpm"] for r in lusc_h2], width=w, color=CORAL, label="LUSC Top-15 Hubs (GTEx Normal Lung)")
for bar in list(b3) + list(b4):
    val = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.4, f"{val:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
axes[1].set_xticks(x)
axes[1].set_xticklabels(m_short2, fontsize=8.5)
axes[1].set_ylim(0, 26)
axes[1].set_ylabel("Median GTEx v8 Normal-Lung TPM (Lower = Safer)")
axes[1].set_title("B. Normal-Lung Expression Safety Profile")
axes[1].legend(frameon=False, loc="upper left", fontsize=8.0)
axes[1].grid(axis="y", alpha=0.25, linestyle="--")
fig.tight_layout()
fig.savefig(FIGS / "fig2_h2_pareto_hubs.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ── FIGURE 3: H3a siRNA Efficacy Leakage Audit (Random CV vs Target-mRNA Locus-Grouped CV vs Cross-Dataset Zero-Shot) ──
ens_rows = [r for r in h3["sirna_benchmarks"] if "Ensemble" in r["model"]]
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))

d_names = ["Hu_2431\n(484 loci)", "MixSet\n(210 loci)", "Taka\n(3 tiled loci)"]
rand_pcc = [next(r["pcc"] for r in ens_rows if r["dataset"] == d and r["split"] == "Random 5-Fold CV") for d in ["Hu_2431", "MixSet", "Taka"]]
grp_pcc = [next(r["pcc"] for r in ens_rows if r["dataset"] == d and r["split"] == "Target-mRNA Grouped CV") for d in ["Hu_2431", "MixSet", "Taka"]]
rand_auc = [next(r["auroc"] for r in ens_rows if r["dataset"] == d and r["split"] == "Random 5-Fold CV") for d in ["Hu_2431", "MixSet", "Taka"]]
grp_auc = [next(r["auroc"] for r in ens_rows if r["dataset"] == d and r["split"] == "Target-mRNA Grouped CV") for d in ["Hu_2431", "MixSet", "Taka"]]

x = np.arange(3)
w = 0.34
b1 = axes[0].bar(x - w / 2, rand_pcc, width=w, color=CORAL, label="Random 5-Fold CV (Leaky)")
b2 = axes[0].bar(x + w / 2, grp_pcc, width=w, color=NAVY, label="Target-mRNA Grouped CV (Leakage-Free)")
for bar in list(b1) + list(b2):
    v = bar.get_height()
    axes[0].text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=8, fontweight="bold")
axes[0].set_xticks(x)
axes[0].set_xticklabels(d_names, fontsize=8.5)
axes[0].set_ylim(0.40, 0.86)
axes[0].set_ylabel("Pearson Correlation (PCC)")
axes[0].set_title("A. Target-mRNA Leakage Audit (Continuous PCC)")
axes[0].legend(frameon=False, loc="upper left", fontsize=8.0)
axes[0].grid(axis="y", alpha=0.25, linestyle="--")

# Panel B: Model comparison on Hu_2431 Target-mRNA Grouped CV + Cross-Dataset Zero-Shot
m_order = ["Ridge", "RandomForest", "XGBoost", "LightGBM", "Ensemble (XGB+LGBM+RF+Ridge)"]
m_labels = ["Ridge", "RF", "XGBoost", "LightGBM", "Ensemble"]
hu_grp = [next(r for r in h3["sirna_benchmarks"] if r["dataset"] == "Hu_2431" and r["split"] == "Target-mRNA Grouped CV" and r["model"] == m) for m in m_order]
xm = np.arange(len(m_labels))
b3 = axes[1].bar(xm - w / 2, [r["pcc"] for r in hu_grp], width=w, color=TEAL, label="Grouped CV PCC")
b4 = axes[1].bar(xm + w / 2, [r["auroc"] for r in hu_grp], width=w, color=NAVY, label="Grouped CV AUROC")
for bar in list(b3) + list(b4):
    v = bar.get_height()
    axes[1].text(bar.get_x() + bar.get_width() / 2, v + 0.012, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
axes[1].set_xticks(xm)
axes[1].set_xticklabels(m_labels, fontsize=8.5)
axes[1].set_ylim(0.45, 0.94)
axes[1].set_ylabel("Score")
axes[1].set_title("B. Model Comparison on Hu_2431 (Grouped CV)")
axes[1].legend(frameon=False, loc="upper left", fontsize=8.0)
axes[1].grid(axis="y", alpha=0.25, linestyle="--")
fig.tight_layout()
fig.savefig(FIGS / "fig3_h3a_sirna_leakage.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ── FIGURE 4: H3b Joint Efficacy vs. Lung 3'-UTR Seed Off-Target Optimization Across Top LUAD & LUSC Hubs ──
fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
for ax, sub in zip(axes, ["LUAD", "LUSC"]):
    drows = [r for r in h3["top_designed_sirnas"] if r["subtype"] == sub]
    genes = [r["gene"] for r in drows]
    e_off = [r["eff_only_7mer_offtargets"] for r in drows]
    p_off = [r["lung_7mer_offtargets"] for r in drows]
    x = np.arange(len(genes))
    w = 0.35
    b1 = ax.bar(x - w / 2, e_off, width=w, color=CORAL, label="Efficacy-Only (beta=0)")
    b2 = ax.bar(x + w / 2, p_off, width=w, color=TEAL, label="Pareto Eq. 4 (beta=0.35)")
    for bar in list(b1) + list(b2):
        v = int(bar.get_height())
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.12, f"{v}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(genes, fontsize=8.5, fontweight="bold")
    ax.set_ylim(0, max(e_off + [3]) + 1.4)
    ax.set_ylabel("Normal-Lung 3'-UTR 7mer Seed Hits")
    ab = next(a for a in h3["h3_offtarget_ablation"] if a["subtype"] == sub)
    ax.set_title(f"{sub} Hubs: -{ab['seed_7mer_reduction_pct']:.1f}% Seed Off-Targets ({ab['eff_delta_pct_pts']:+.2f} pp Eff.)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")
axes[0].legend(frameon=False, loc="upper left", fontsize=8.2)
fig.tight_layout()
fig.savefig(FIGS / "fig4_h3b_offtarget_design.png", dpi=300, bbox_inches="tight")
plt.close(fig)

# ── Export Canonical LaTeX Macros (main_numbers.tex) ──
luad_h1_prop = next(r for r in h1["h1_ablation"] if r["subtype"] == "LUAD" and "Proposed" in r["method"])
luad_h1_pa = next(r for r in h1["h1_ablation"] if r["subtype"] == "LUAD" and "Path A" in r["method"])
luad_h1_pb = next(r for r in h1["h1_ablation"] if r["subtype"] == "LUAD" and "Path B" in r["method"])
luad_h1_nc = next(r for r in h1["h1_ablation"] if r["subtype"] == "LUAD" and "Naive" in r["method"])
lusc_h1_prop = next(r for r in h1["h1_ablation"] if r["subtype"] == "LUSC" and "Proposed" in r["method"])
lusc_h1_pa = next(r for r in h1["h1_ablation"] if r["subtype"] == "LUSC" and "Path A" in r["method"])
lusc_h1_nc = next(r for r in h1["h1_ablation"] if r["subtype"] == "LUSC" and "Naive" in r["method"])

luad_h2_prop = next(r for r in h2["h2_ablation"] if r["subtype"] == "LUAD" and "Proposed" in r["method"])
luad_h2_topo = next(r for r in h2["h2_ablation"] if r["subtype"] == "LUAD" and "Topological" in r["method"])
luad_h2_cox = next(r for r in h2["h2_ablation"] if r["subtype"] == "LUAD" and "Single-Obj" in r["method"])
lusc_h2_prop = next(r for r in h2["h2_ablation"] if r["subtype"] == "LUSC" and "Proposed" in r["method"])
lusc_h2_cox = next(r for r in h2["h2_ablation"] if r["subtype"] == "LUSC" and "Single-Obj" in r["method"])

h3_luad = next(a for a in h3["h3_offtarget_ablation"] if a["subtype"] == "LUAD")
h3_lusc = next(a for a in h3["h3_offtarget_ablation"] if a["subtype"] == "LUSC")
total_cands_screened = sum(r["n_candidates_screened"] for r in h3["top_designed_sirnas"])

macros_list = [
    ("NPairedLUAD", f"{h1['paired_tcga_luad']}"),
    ("NPairedLUSC", f"{h1['paired_tcga_lusc']}"),
    ("PathBAUROC", f"{h1['path_b_5fold_auroc']:.4f}"),
    ("PathBAUPR", f"{h1['path_b_5fold_aupr']:.4f}"),
    ("NCandTrips", f"{h1['candidate_triplets_total']:,}"),
    ("NLUADTrips", f"{h1['luad_sig_triplets']:,}"),
    ("NLUSCTrips", f"{h1['lusc_sig_triplets']:,}"),
    ("LUADRepProp", f"{luad_h1_prop['ext_replication_pct']:.1f}\\%"),
    ("LUADRepPathA", f"{luad_h1_pa['ext_replication_pct']:.1f}\\%"),
    ("LUADRepPathB", f"{luad_h1_pb['ext_replication_pct']:.1f}\\%"),
    ("LUADStoichProp", f"{luad_h1_prop['stoich_plausible_pct']:.1f}\\%"),
    ("LUADStoichNaive", f"{luad_h1_nc['stoich_plausible_pct']:.1f}\\%"),
    ("LUSCRepProp", f"{lusc_h1_prop['ext_replication_pct']:.1f}\\%"),
    ("LUSCRepPathA", f"{lusc_h1_pa['ext_replication_pct']:.1f}\\%"),
    ("LUSCStoichProp", f"{lusc_h1_prop['stoich_plausible_pct']:.1f}\\%"),
    ("LUSCStoichNaive", f"{lusc_h1_nc['stoich_plausible_pct']:.1f}\\%"),
    ("LUADCVProp", f"{luad_h2_prop['tcga_5fold_cindex']:.4f}"),
    ("LUADExtProp", f"{luad_h2_prop['ext_mean_cindex']:.4f}"),
    ("LUADExtTopo", f"{luad_h2_topo['ext_mean_cindex']:.4f}"),
    ("LUADGTExProp", f"{luad_h2_prop['gtex_median_normal_tpm']:.2f}"),
    ("LUADGTExCox", f"{luad_h2_cox['gtex_median_normal_tpm']:.2f}"),
    ("LUSCGTExProp", f"{lusc_h2_prop['gtex_median_normal_tpm']:.2f}"),
    ("LUSCGTExCox", f"{lusc_h2_cox['gtex_median_normal_tpm']:.2f}"),
    ("NSiRNAAssays", "3,535"),
    ("NSiRNAScreened", f"{total_cands_screened:,}"),
    ("LUADSeedRed", f"{h3_luad['seed_7mer_reduction_pct']:.1f}\\%"),
    ("LUADRoffRed", f"{h3_luad['roff_reduction_pct']:.1f}\\%"),
    ("LUADEffDelta", f"{h3_luad['eff_delta_pct_pts']:+.2f}"),
    ("LUSCSeedRed", f"{h3_lusc['seed_7mer_reduction_pct']:.1f}\\%"),
    ("LUSCRoffRed", f"{h3_lusc['roff_reduction_pct']:.1f}\\%"),
    ("LUSCEffDelta", f"{h3_lusc['eff_delta_pct_pts']:+.2f}"),
]
with open(MS / "main_numbers.tex", "w") as f:
    for k, v in macros_list:
        f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

print(f"Generated 4 publication figures (300 DPI) in {FIGS} and {len(macros_list)} canonical macros in {MS / 'main_numbers.tex'}.")
