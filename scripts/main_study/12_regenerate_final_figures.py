#!/usr/bin/env python3
"""
Upgrades all 7 Main Research Paper figures to the Nature / Briefings in Bioinformatics
editorial vector aesthetic (matching the SLR figures), under these conventions:
  - Exact 7.16-in double-column width drawn at final size (no scaling distortion)
  - Embedded TrueType vector PDFs (pdf.fonttype=42) + 300 DPI PNG visual previews
  - Refined Okabe-Ito colorblind-safe editorial palette (zero harsh black borders or
    heavy black diagonal hatching; luminance tiers, marker shapes, dashed/solid styles,
    shadowed architectural cards, and crisp direct annotations).
"""
import json
import pathlib
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
RES = ROOT / "results"
FIG_DIR = BUILD / "manuscript/figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Refined Editorial Okabe-Ito Colorblind-Safe Palette
PAL = {
    "navy": "#0F3D6E",
    "blue": "#0072B2",
    "sky": "#56B4E9",
    "teal": "#009E73",
    "vermilion": "#D55E00",
    "amber": "#E69F00",
    "purple": "#9E4F86",
    "ink": "#1E293B",
    "muted": "#64748B",
    "slate": "#94A3B8",
    "grid": "#E2E8F0",
    "track": "#F1F5F9",
    "card": "#F8FAFC",
    "shadow": "#CBD5E1",
}

W_DBL = 7.16

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 7.6,
    "axes.titlesize": 8.3,
    "axes.titleweight": "bold",
    "axes.titlecolor": PAL["ink"],
    "axes.labelsize": 7.5,
    "axes.labelcolor": PAL["ink"],
    "axes.edgecolor": "#CBD5E1",
    "axes.linewidth": 0.75,
    "xtick.color": PAL["ink"],
    "ytick.color": PAL["ink"],
    "xtick.labelsize": 6.9,
    "ytick.labelsize": 6.9,
    "legend.fontsize": 6.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "figure.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Load all verified empirical JSON artifacts
h1 = json.load(open(RES / "stage2_3_h1_results.json"))
h2 = json.load(open(RES / "stage4_5_h2_results.json"))
h3 = json.load(open(RES / "stage6_7_h3_results.json"))
depmap = json.load(open(RES / "depmap_opentargets_hub_validation.json"))
# The frozen validation file covers the eight hubs of the original run. When the network is
# re-derived the hub panel changes, so merge any extra-hub file produced by
# 10_depmap_opentargets_validation.py --genes and keep only the hubs now prioritized. The
# frozen file is read, never written.
_extra = RES / "depmap_opentargets_new_hubs.json"
if _extra.exists():
    depmap.update(json.load(open(_extra)))
exp_a = json.load(open(RES / "expansion_pathb_hyperedge.json"))
exp_b = json.load(open(RES / "expansion_km_sensitivity.json"))
exp_c = json.load(open(RES / "expansion_stage7_utrome_tm.json"))

# Counts the pipeline architecture figure used to hardcode. Both change whenever the network
# is re-derived, so they are read from the expansion results instead.
N_CANDIDATES = exp_c["total_screened_candidates"]
N_HUBS = len(exp_c["top1_per_hub_beta035_200bg"])
_current_hubs = {r["gene"] for r in exp_c["top1_per_hub_beta035_200bg"]}
depmap = {g: v for g, v in depmap.items() if g in _current_hubs}
_absent = sorted(_current_hubs - set(depmap))
if _absent:
    raise SystemExit(
        f"no DepMap/Open Targets record for prioritized hub(s) {_absent}: run "
        f"10_depmap_opentargets_validation.py --genes SYMBOL:ENSGID for each and write the "
        f"result to {_extra}"
    )

# Figure annotations that used to be hardcoded. Every one of them went stale when the
# network was re-derived, while the manuscript text was correct, so they are derived here.
PATHB_PROD_AUROC = exp_a["pairwise_5fold_cv"]["XGBoost"]["auroc_mean"]
TRIPS_LUAD = h1["luad_sig_triplets"]
TRIPS_LUSC = h1["lusc_sig_triplets"]
_ab = {(r["subtype"], r["method"]): r for r in h1["h1_ablation"]}
STOICH_GAIN_LUAD = (_ab[("LUAD", "Proposed Dual-Path Stoich. Fusion")]["stoich_plausible_pct"]
                    / _ab[("LUAD", "Naive Correlation-Only ceRNA")]["stoich_plausible_pct"])
_h2 = {(r["subtype"], r["method"]): r for r in h2["h2_ablation"]}
GTEX_GAIN_LUAD = (_h2[("LUAD", "Single-Obj Survival Cox Only")]["gtex_median_normal_tpm"]
                  / _h2[("LUAD", "Proposed Pareto Multi-Obj (Eq. 3)")]["gtex_median_normal_tpm"])
_taka = {(r["split"], r["model"]): r for r in h3["sirna_benchmarks"] if r["dataset"] == "Taka"}
LEAK_DELTA = (_taka[("Target-mRNA Grouped CV", "Ensemble (XGB+LGBM+RF+Ridge)")]["pcc"]
              - _taka[("Random 5-Fold CV", "Ensemble (XGB+LGBM+RF+Ridge)")]["pcc"])
_tm = exp_c["top1_per_hub_beta035_200bg"]
N_TM_SAFE = sum(1 for r in _tm if r["tm_safe_lt_21_5"])


def save_both(fig, stem):
    fig.savefig(FIG_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight", pad_inches=0.05)
    fig.savefig(FIG_DIR / f"{stem}.png", format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved editorial vector PDF + PNG: {stem}")


def shadow_box(ax, x, y, w, h, fc="white", ec=PAL["grid"], lw=0.95, r=1.0, z=2):
    ax.add_patch(FancyBboxPatch((x + 0.35, y - 0.35), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                lw=0, facecolor=PAL["shadow"], alpha=0.35, zorder=z - 1))
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0.0,rounding_size={r}",
                                lw=lw, edgecolor=ec, facecolor=fc, zorder=z))


def pill(ax, x, y, w, h, text, fc, tc="white", fs=5.2, bold=True, z=5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.0,rounding_size=0.8",
                                lw=0, facecolor=fc, zorder=z))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, fontweight="bold" if bold else "normal", color=tc, zorder=z + 1)


def arrow(ax, x1, y1, x2, y2, color=PAL["ink"]):
    ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2),
                                 arrowstyle="-|>,head_length=4.0,head_width=2.3",
                                 lw=1.1, color=color, zorder=6))


# =========================================================================
# FIG 0: ARCHITECTURAL SEVEN-STAGE LEAKAGE-FREE PIPELINE (7.16 in)
# =========================================================================
fig, ax = plt.subplots(figsize=(W_DBL, 3.35))
ax.set_xlim(0, 100)
ax.set_ylim(0, 48)
ax.axis("off")


def draw_stage_card(x, y, w, h, step_num, title, lines, accent, fc):
    shadow_box(ax, x, y, w, h, fc=fc, ec=accent, lw=0.95, r=1.1, z=2)
    ax.add_patch(FancyBboxPatch((x, y + h - 4.8), w, 4.8, boxstyle="round,pad=0.0,rounding_size=1.1",
                                lw=0, facecolor=accent, zorder=3))
    ax.add_patch(Rectangle((x, y + h - 4.8), w, 1.5, lw=0, facecolor=accent, zorder=3))
    pill(ax, x + 0.9, y + h - 3.65, 4.3, 2.5, step_num, fc="white", tc=accent, fs=5.1, z=5)
    ax.text(x + 5.8, y + h - 2.4, title, ha="left", va="center",
            fontsize=5.95, fontweight="bold", color="white", zorder=4)
    sy = y + h - 6.7
    for i, ln in enumerate(lines):
        ax.text(x + 1.0, sy - i * 3.65, ln, ha="left", va="top", fontsize=5.35, color=PAL["ink"], zorder=4)


draw_stage_card(
    0.6, 13.8, 22.4, 32.8, "S1", "Public Cohorts",
    ["• TCGA-LUAD (510 T / 59 N)",
     "• TCGA-LUSC (485 T / 51 N)",
     "• GEO: GSE31210 (n=226),",
     "  GSE30219 (85/61); GSE19188",
     "• ENCORI CLIP + miRDB v6",
     "• GTEx v8 Lung & DepMap",
     "• OligoFormer (3,535 assays)"],
    accent=PAL["muted"], fc="#F8FAFC"
)
draw_stage_card(
    25.8, 13.8, 22.8, 32.8, "S2–3", "ceRNA (H1)",
    ["• Path A: CLIP + miRDB (≥90)",
     "• Path B: Edge-disjoint SVD",
     f"  + XGBoost ({PATHB_PROD_AUROC:.3f} AUROC)",
     "• Dual-path fusion (Eq. 1–2)",
     "• Stoichiometry + partial ρ",
     "  gating W_stoich (Eq. 3)",
     f"• {TRIPS_LUAD/1000:.0f}k LUAD / {TRIPS_LUSC/1000:.0f}k LUSC trips"],
    accent=PAL["navy"], fc="#F6FAFE"
)
draw_stage_card(
    51.4, 13.8, 22.6, 32.8, "S4–5", "Hubs (H2)",
    ["• Centrality T + Survival P",
     "  + GTEx Safety S (Eq. 4)",
     "• Nested 5-fold patient CV",
     "• Zero-shot GEO KM & C-idx",
     "• DepMap CRISPR (136 lines)",
     "  + Open Targets validation",
     f"• {N_HUBS} unique oncogenic hubs"],
    accent=PAL["teal"], fc="#F6FCF9"
)
draw_stage_card(
    76.8, 13.8, 22.6, 32.8, "S6–7", "siRNA (H3)",
    ["• 170 seq + thermo features",
     "• 15-mer locus-grouped CV",
     "  & cross-lab zero-shot test",
     f"• {N_CANDIDATES:,} Ensembl candidates",
     "• Joint potency vs 200-GTEx",
     "  off-target (Eq. 5, β=0.35)",
     "• siDirect 2.0 Tm < 21.5 °C"],
    accent=PAL["vermilion"], fc="#FFF9F6"
)

arrow(ax, 23.3, 30.2, 25.5, 30.2)
arrow(ax, 48.9, 30.2, 51.1, 30.2)
arrow(ax, 74.3, 30.2, 76.5, 30.2)

shadow_box(ax, 0.6, 0.8, 98.8, 10.6, fc="#FFFDF5", ec=PAL["amber"], lw=0.95, r=1.0, z=2)
ax.text(50.0, 9.75, "Strict Anti-Leakage Firewalls Enforced Across All Seven Stages",
        ha="center", va="center", fontsize=6.1, fontweight="bold", color="#92400E", zorder=4)

fw_cards = [
    (1.8, 1.7, 30.8, 6.4, "1. Graph Firewall", "Edge-disjoint folds; all test\nhyperedge legs removed pre-SVD"),
    (34.6, 1.7, 30.8, 6.4, "2. Survival Firewall", "Inside-fold top-15 Cox selection\n& train-only standardization"),
    (67.4, 1.7, 30.8, 6.4, "3. siRNA Firewall", "15-mer locus-grouped CV &\ncross-laboratory zero-shot test"),
]
for gx, gy, gw, gh, gtitle, gbody in fw_cards:
    ax.add_patch(FancyBboxPatch((gx, gy), gw, gh, boxstyle="round,pad=0.0,rounding_size=0.7",
                                lw=0.65, edgecolor=PAL["amber"], facecolor="white", zorder=4))
    ax.text(gx + gw / 2, gy + 5.1, gtitle, ha="center", va="center", fontsize=5.5, fontweight="bold", color="#92400E", zorder=5)
    ax.text(gx + gw / 2, gy + 2.35, gbody, ha="center", va="center", fontsize=4.95, color=PAL["ink"], linespacing=1.22, zorder=5)

save_both(fig, "fig0_pipeline_architecture")


# =========================================================================
# FIG 1: H1 DUAL-PATH STOICHIOMETRY-AWARE ceRNA ABLATION (7.16 in)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DBL, 2.85))
methods_order = [
    ("Path A Only (DB Intersection)", "Path A", PAL["sky"]),
    ("Path B Only (Graph Link Pred.)", "Path B", PAL["amber"]),
    ("Naive Correlation-Only ceRNA", "Naive Corr.", PAL["slate"]),
    ("Proposed Dual-Path Stoich. Fusion", "Proposed", PAL["navy"]),
]
h1_luad = {r["method"]: r for r in h1["h1_ablation"] if r["subtype"] == "LUAD"}
h1_lusc = {r["method"]: r for r in h1["h1_ablation"] if r["subtype"] == "LUSC"}

x = np.arange(2)
bw = 0.185
for idx, (mkey, mlbl, col) in enumerate(methods_order):
    v_rep = [h1_luad[mkey]["ext_replication_pct"], h1_lusc[mkey]["ext_replication_pct"]]
    v_sto = [h1_luad[mkey]["stoich_plausible_pct"], h1_lusc[mkey]["stoich_plausible_pct"]]
    offs = (idx - 1.5) * bw
    b1 = ax1.bar(x + offs, v_rep, width=bw * 0.90, color=col, lw=0, zorder=3, label=mlbl)
    b2 = ax2.bar(x + offs, v_sto, width=bw * 0.90, color=col, lw=0, zorder=3, label=mlbl)
    for rect, val in zip(b1, v_rep):
        ax1.text(rect.get_x() + rect.get_width() / 2, val + 1.5, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=6.0,
                 fontweight="bold" if idx == 3 else "normal",
                 color=PAL["navy"] if idx == 3 else PAL["ink"])
    for rect, val in zip(b2, v_sto):
        ax2.text(rect.get_x() + rect.get_width() / 2, val + 1.8, f"{val:.1f}",
                 ha="center", va="bottom", fontsize=6.0,
                 fontweight="bold" if idx == 3 else "normal",
                 color=PAL["navy"] if idx == 3 else PAL["ink"])

# Highlight Proposed mechanistic leap in Panel (b)
ax2.annotate(f"{STOICH_GAIN_LUAD:.1f}× vs Naive", xy=(0 + 1.5 * bw + 0.08, 79.0), xytext=(0.56, 86.0),
             ha="center", va="center", fontsize=5.8, fontweight="bold", color=PAL["navy"],
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#F0F7FB", edgecolor=PAL["navy"], lw=0.7),
             arrowprops=dict(arrowstyle="-|>", color=PAL["navy"], lw=0.85))

for ax, ylab, panel_lbl, ymax in [
    (ax1, "External GEO Replication (%)", "(a) External Co-Expression Replication", 80),
    (ax2, "Stoich. + Neg. miR Compliance (%)", "(b) Mechanistic Compliance (In-Cohort)", 102),
]:
    ax.set_xticks(x)
    ax.set_xticklabels(["LUAD (GSE31210, n=226)", "LUSC (GSE30219, n=61)"])
    ax.set_ylabel(ylab)
    ax.set_title(panel_lbl, loc="left", pad=7)
    ax.set_ylim(0, ymax)
    ax.grid(axis="y", color=PAL["grid"], lw=0.55, zorder=0)
    ax.tick_params(axis="x", length=0)

ax1.legend(loc="upper right", ncol=2, frameon=True, facecolor="white", edgecolor=PAL["grid"])
plt.tight_layout(w_pad=1.4)
save_both(fig, "fig1_h1_cerna_ablation")


# =========================================================================
# FIG 2: H2 PARETO HUB PRIORITIZATION (7.16 in)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DBL, 2.85))
h2_methods = [
    ("Topological Hubs Only", "Topo. Only", PAL["slate"]),
    ("Differential Expression Only", "DE Only", PAL["sky"]),
    ("Single-Obj Survival Cox Only", "Cox Only", PAL["amber"]),
    ("Proposed Pareto Multi-Obj (Eq. 3)", "Proposed", PAL["teal"]),
]
h2_luad = {r["method"]: r for r in h2["h2_ablation"] if r["subtype"] == "LUAD"}
h2_lusc = {r["method"]: r for r in h2["h2_ablation"] if r["subtype"] == "LUSC"}

x = np.arange(2)
bw = 0.185
for idx, (mkey, mlbl, col) in enumerate(h2_methods):
    vals = [h2_luad[mkey]["tcga_5fold_cindex"], h2_luad[mkey]["ext_mean_cindex"]]
    offs = (idx - 1.5) * bw
    bars = ax1.bar(x + offs, vals, width=bw * 0.90, color=col, lw=0, zorder=3, label=mlbl)
    for rect, v in zip(bars, vals):
        ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}",
                 ha="center", va="bottom", fontsize=5.8,
                 fontweight="bold" if idx == 3 else "normal",
                 color=PAL["teal"] if idx == 3 else PAL["ink"])
ax1.axhline(0.5, color=PAL["muted"], linestyle="--", lw=0.75, zorder=2)
ax1.set_xticks(x)
ax1.set_xticklabels(["TCGA-LUAD 5-Fold CV", "External GEO Mean"])
ax1.set_ylabel("Harrell's C-Index")
ax1.set_title("(a) LUAD Prognostic Concordance", loc="left", pad=7)
ax1.set_ylim(0.45, 0.77)
ax1.grid(axis="y", color=PAL["grid"], lw=0.55, zorder=0)
ax1.tick_params(axis="x", length=0)
ax1.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor=PAL["grid"])

for idx, (mkey, mlbl, col) in enumerate(h2_methods):
    vals = [h2_luad[mkey]["gtex_median_normal_tpm"], h2_lusc[mkey]["gtex_median_normal_tpm"]]
    offs = (idx - 1.5) * bw
    bars = ax2.bar(x + offs, vals, width=bw * 0.90, color=col, lw=0, zorder=3, label=mlbl)
    for rect, v in zip(bars, vals):
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.45, f"{v:.1f}",
                 ha="center", va="bottom", fontsize=6.0,
                 fontweight="bold" if idx == 3 else "normal",
                 color=PAL["teal"] if idx == 3 else PAL["ink"])

ax2.annotate(f"{GTEX_GAIN_LUAD:.1f}× safer\nvs Cox-only", xy=(0 + 1.5 * bw, 4.1), xytext=(0.48, 12.2),
             ha="center", va="center", fontsize=5.8, fontweight="bold", color=PAL["teal"],
             bbox=dict(boxstyle="round,pad=0.25", facecolor="#F0FAF6", edgecolor=PAL["teal"], lw=0.75),
             arrowprops=dict(arrowstyle="-|>", color=PAL["teal"], lw=0.85))
ax2.set_xticks(x)
ax2.set_xticklabels(["LUAD Top-15 Panel", "LUSC Top-15 Panel"])
ax2.set_ylabel("GTEx Normal-Lung Median TPM (Lower = Safer)")
ax2.set_title("(b) Normal-Lung Expression Burden", loc="left", pad=7)
ax2.set_ylim(0, 26.5)
ax2.grid(axis="y", color=PAL["grid"], lw=0.55, zorder=0)
ax2.tick_params(axis="x", length=0)

plt.tight_layout(w_pad=1.4)
save_both(fig, "fig2_h2_pareto_hubs")


# =========================================================================
# FIG 3: H3a siRNA TARGET-mRNA LEAKAGE AUDIT (7.16 in)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DBL, 2.85))
b_rows = h3["sirna_benchmarks"]
ens_map = {(r["dataset"], r["split"]): r for r in b_rows if "Ensemble" in r["model"]}
taka3_pcc = exp_c["taka_3fold_random_ctrl"]["pcc"]

dsets = ["Hu_2431\n(484 loci)", "MixSet\n(210 loci)", "Taka\n(3 tiled loci)"]
rand_pcc = [ens_map[("Hu_2431", "Random 5-Fold CV")]["pcc"], ens_map[("MixSet", "Random 5-Fold CV")]["pcc"], ens_map[("Taka", "Random 5-Fold CV")]["pcc"]]
grp_pcc = [ens_map[("Hu_2431", "Target-mRNA Grouped CV")]["pcc"], ens_map[("MixSet", "Target-mRNA Grouped CV")]["pcc"], ens_map[("Taka", "Target-mRNA Grouped CV")]["pcc"]]

x = np.arange(3)
bw = 0.29
b_r = ax1.bar(x - bw / 2, rand_pcc, width=bw * 0.90, color=PAL["amber"], lw=0, zorder=3, label="Random 5-Fold CV")
b_g = ax1.bar(x + bw / 2, grp_pcc, width=bw * 0.90, color=PAL["navy"], lw=0, zorder=3, label="15-mer Locus-Grouped CV")
ax1.scatter([2 - bw / 2], [taka3_pcc], color=PAL["vermilion"], marker="D", s=30, edgecolor="white", lw=0.6, zorder=6, label="Taka 3-Fold Random Ctrl")

for rect, v in zip(b_r, rand_pcc):
    ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.011, f"{v:.3f}", ha="center", va="bottom", fontsize=6.0, color=PAL["ink"])
for rect, v in zip(b_g, grp_pcc):
    ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.011, f"{v:.3f}", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=PAL["navy"])

ax1.annotate(f"{LEAK_DELTA:+.4f}\nleakage".replace("-", "\u2212"), xy=(2 + bw / 2, 0.745), xytext=(1.32, 0.815),
             ha="center", va="center", fontsize=5.7, fontweight="bold", color=PAL["vermilion"],
             bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF9F6", edgecolor=PAL["vermilion"], lw=0.7),
             arrowprops=dict(arrowstyle="-|>", color=PAL["vermilion"], lw=0.85))

ax1.set_xticks(x)
ax1.set_xticklabels(dsets)
ax1.set_ylabel("Pearson Correlation (PCC)")
ax1.set_title("(a) Random vs. Locus-Grouped CV", loc="left", pad=7)
ax1.set_ylim(0.45, 0.87)
ax1.grid(axis="y", color=PAL["grid"], lw=0.55, zorder=0)
ax1.tick_params(axis="x", length=0)
ax1.legend(loc="upper left", fontsize=5.9, frameon=True, facecolor="white", edgecolor=PAL["grid"])

hu_grp = [r for r in b_rows if r["dataset"] == "Hu_2431" and r["split"] == "Target-mRNA Grouped CV"]
m_labels = ["Ridge", "RF", "XGB", "LGBM", "Ensemble"]
m_keys = ["Ridge", "RandomForest", "XGBoost", "LightGBM", "Ensemble (XGB+LGBM+RF+Ridge)"]
m_lookup = {r["model"]: r for r in hu_grp}
pccs = [m_lookup[k]["pcc"] for k in m_keys]
aucs = [m_lookup[k]["auroc"] for k in m_keys]

xm = np.arange(len(m_labels))
bw2 = 0.34
bp = ax2.bar(xm - bw2 / 2, pccs, width=bw2 * 0.90, color=PAL["sky"], lw=0, zorder=3, label="PCC")
ba = ax2.bar(xm + bw2 / 2, aucs, width=bw2 * 0.90, color=PAL["teal"], lw=0, zorder=3, label="AUROC")
for i, (rect, v) in enumerate(zip(bp, pccs)):
    ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.011, f"{v:.3f}", ha="center", va="bottom",
             fontsize=5.7, fontweight="bold" if i == 4 else "normal", color=PAL["ink"])
for i, (rect, v) in enumerate(zip(ba, aucs)):
    ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.011, f"{v:.3f}", ha="center", va="bottom",
             fontsize=5.7, fontweight="bold" if i == 4 else "normal", color=PAL["teal"] if i == 4 else PAL["ink"])

ax2.set_xticks(xm)
ax2.set_xticklabels(m_labels)
ax2.set_ylabel("Grouped-CV Score (Hu_2431)")
ax2.set_title("(b) Learner Ablation (Locus-Grouped CV)", loc="left", pad=7)
ax2.set_ylim(0.50, 0.97)
ax2.grid(axis="y", color=PAL["grid"], lw=0.55, zorder=0)
ax2.tick_params(axis="x", length=0)
ax2.legend(loc="upper left", ncol=2, frameon=True, facecolor="white", edgecolor=PAL["grid"])

plt.tight_layout(w_pad=1.4)
save_both(fig, "fig3_h3a_sirna_leakage")


# =========================================================================
# FIG 4: H3b BASELINE 40-TRANSCRIPT OFF-TARGET ABLATION (7.16 in)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DBL, 2.75))
ab = {r["subtype"]: r for r in h3["h3_offtarget_ablation"]}
x = np.arange(2)
bw = 0.31

hits_eff = [ab["LUAD"]["eff_only_mean_7mer"], ab["LUSC"]["eff_only_mean_7mer"]]
hits_par = [ab["LUAD"]["pareto_mean_7mer"], ab["LUSC"]["pareto_mean_7mer"]]
b1 = ax1.bar(x - bw / 2, hits_eff, width=bw * 0.90, color=PAL["vermilion"], lw=0, zorder=3, label="Efficacy-Only ($\\beta=0$)")
b2 = ax1.bar(x + bw / 2, hits_par, width=bw * 0.90, color=PAL["teal"], lw=0, zorder=3, label="Joint Pareto ($\\beta=0.35$)")
for rect, v in zip(b1, hits_eff):
    ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=6.2, color=PAL["ink"])
for rect, v, red in zip(b2, hits_par, [ab["LUAD"]["seed_7mer_reduction_pct"], ab["LUSC"]["seed_7mer_reduction_pct"]]):
    ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.12, f"{v:.2f}\n(−{red:.1f}%)", ha="center", va="bottom",
             fontsize=6.0, fontweight="bold", color=PAL["teal"],
             bbox=dict(boxstyle="round,pad=0.18", facecolor="#F0FAF6", edgecolor=PAL["teal"], lw=0.6))
ax1.set_xticks(x)
ax1.set_xticklabels(["LUAD Top-5 Hubs", "LUSC Top-5 Hubs"])
ax1.set_ylabel("Mean 7mer Seed Hits (40 Lung UTRs)")
ax1.set_title("(a) Normal-Lung 7mer Off-Target Burden", loc="left", pad=7)
ax1.set_ylim(0, 3.65)
ax1.grid(axis="y", color=PAL["grid"], lw=0.55, zorder=0)
ax1.tick_params(axis="x", length=0)
ax1.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=PAL["grid"])

eff_only = [ab["LUAD"]["eff_only_mean_eff"], ab["LUSC"]["eff_only_mean_eff"]]
eff_par = [ab["LUAD"]["pareto_mean_eff"], ab["LUSC"]["pareto_mean_eff"]]
ax2.axhspan(0.80, 0.91, color="#F0F7FB", zorder=0)
ax2.axhline(0.80, color=PAL["blue"], lw=0.7, linestyle=":", zorder=1)
b3 = ax2.bar(x - bw / 2, eff_only, width=bw * 0.90, color=PAL["amber"], lw=0, zorder=3, label="Efficacy-Only ($\\beta=0$)")
b4 = ax2.bar(x + bw / 2, eff_par, width=bw * 0.90, color=PAL["navy"], lw=0, zorder=3, label="Joint Pareto ($\\beta=0.35$)")
for rect, v in zip(b3, eff_only):
    ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.1, color=PAL["ink"])
for rect, v in zip(b4, eff_par):
    ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold", color=PAL["navy"])
ax2.set_xticks(x)
ax2.set_xticklabels(["LUAD Top-5 Hubs", "LUSC Top-5 Hubs"])
ax2.set_ylabel("Mean Predicted Knockdown Efficacy")
ax2.set_title("(b) Knockdown Potency Preservation", loc="left", pad=7)
ax2.set_ylim(0.65, 0.91)
ax2.grid(axis="y", color=PAL["grid"], lw=0.55, zorder=0)
ax2.tick_params(axis="x", length=0)
ax2.legend(loc="upper right", frameon=True, facecolor="white", edgecolor=PAL["grid"])

plt.tight_layout(w_pad=1.4)
save_both(fig, "fig4_h3b_offtarget_design")


# =========================================================================
# FIG 5: KM SURVIVAL (3 COHORTS) + DEPMAP CRISPR LOLLIPOP (7.16 in, 2x2)
# =========================================================================
fig, axes = plt.subplots(2, 2, figsize=(W_DBL, 4.55))
km_specs = [
    (axes[0, 0], "TCGA_LUAD_OOF", "(a) TCGA-LUAD (Inside-Fold 5-Fold OOF)"),
    (axes[0, 1], "GSE31210_LUAD", "(b) External GSE31210 (LUAD Zero-Shot)"),
    (axes[1, 0], "GSE30219_LUAD", "(c) External GSE30219 (LUAD Zero-Shot)"),
]
for ax, key, title in km_specs:
    d = exp_b["km_curves"][key]
    t = np.array(d["time_years"])
    s_lo = np.array(d["surv_low"])
    s_hi = np.array(d["surv_high"])
    ax.step(t, s_lo, where="post", color=PAL["navy"], lw=1.7, linestyle="-", label=f"Low Risk (n={d['n_low']})", zorder=4)
    ax.step(t, s_hi, where="post", color=PAL["vermilion"], lw=1.7, linestyle="--", label=f"High Risk (n={d['n_high']})", zorder=4)
    ax.fill_between(t, s_hi, s_lo, step="post", color=PAL["sky"], alpha=0.14, zorder=2)
    ax.set_title(title, loc="left", pad=6)
    ax.set_xlabel("Overall Survival (Years)")
    ax.set_ylabel("Survival Probability")
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(0.0, 10.0)
    ax.grid(color=PAL["grid"], lw=0.55, zorder=0)
    p_str = f"{d['logrank_p']:.2e}" if d["logrank_p"] < 0.001 else f"{d['logrank_p']:.4f}"
    ax.text(0.03, 0.07,
            f"n={d['n_total']} ({d['n_events']} events) | C={d['c_index']:.3f}\nHR={d['hr_high_vs_low']:.2f} | Log-rank p={p_str}",
            transform=ax.transAxes, fontsize=6.2, color=PAL["ink"],
            bbox=dict(boxstyle="round,pad=0.28", facecolor="white", edgecolor=PAL["grid"], alpha=0.95), zorder=5)
    ax.legend(loc="upper right", fontsize=6.2, frameon=True, facecolor="white", edgecolor=PAL["grid"])

ax_d = axes[1, 1]
dm_rows = sorted([{"gene": k, **v} for k, v in depmap.items()], key=lambda r: r["depmap_lung_median_chronos"])
genes = [f"{r['gene']}†" if r.get("is_pan_essential") else r["gene"] for r in dm_rows]
chronos = [r["depmap_lung_median_chronos"] for r in dm_rows]
ot_scores = [r["opentargets_lung_score"] for r in dm_rows]
yp = np.arange(len(genes))

ax_d.axvspan(-2.45, -0.5, color="#FFF5F2", zorder=0)
for i in range(len(genes)):
    if i % 2 == 0:
        ax_d.axhspan(i - 0.44, i + 0.44, color=PAL["card"], alpha=0.65, zorder=1)

for i, (r, c, o) in enumerate(zip(dm_rows, chronos, ot_scores)):
    is_pe = r.get("is_pan_essential")
    col = PAL["vermilion"] if is_pe else (PAL["amber"] if o >= 0.1 else PAL["slate"])
    mk = "D" if is_pe else ("o" if o >= 0.1 else "s")
    ax_d.hlines(i, 0.0, c, color=col, lw=2.5, zorder=3)
    ax_d.scatter([c], [i], color=col, marker=mk, s=36, edgecolor="white", lw=0.6, zorder=4)
    if c < -0.9:
        ax_d.text(c + 0.10, i, f"{c:.2f} | OT={o:.2f}", va="center", ha="left", fontsize=5.8,
                  color=PAL["vermilion"], fontweight="bold",
                  bbox=dict(boxstyle="round,pad=0.16", facecolor="white", edgecolor=PAL["vermilion"], lw=0.55), zorder=5)
    else:
        ax_d.text(max(c, 0.0) + 0.08, i, f"OT={o:.2f}", va="center", ha="left", fontsize=5.9, color=PAL["ink"], zorder=5)

ax_d.axvline(-0.5, color=PAL["vermilion"], linestyle="--", lw=0.95, zorder=2, label="Essentiality (−0.5)")
ax_d.axvline(0.0, color=PAL["muted"], linestyle="-", lw=0.75, zorder=2)
ax_d.set_yticks(yp)
ax_d.set_yticklabels(genes, fontweight="bold", fontsize=6.6)
ax_d.invert_yaxis()
ax_d.set_xlabel("DepMap Chronos (136 Lung Lines)")
ax_d.set_title("(d) DepMap CRISPR & Open Targets", loc="left", pad=6)
ax_d.set_xlim(-2.35, 0.72)
ax_d.grid(axis="x", color=PAL["grid"], lw=0.55, zorder=0)
ax_d.tick_params(axis="y", length=0)
ax_d.legend(loc="lower left", fontsize=6.0, frameon=True, facecolor="white", edgecolor=PAL["grid"])

plt.tight_layout(h_pad=1.1, w_pad=1.3)
save_both(fig, "fig5_km_depmap_validation")


# =========================================================================
# FIG 6: 200-TRANSCRIPT BETA PARETO FRONTIER + SEED Tm LOLLIPOP (7.16 in)
# =========================================================================
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(W_DBL, 2.95))
fr = exp_c["beta_frontier"]
hits_all = [r["all_mean_7mer_hits"] for r in fr]
eff_all = [r["all_mean_eff"] for r in fr]
hits_luad = [r["luad_mean_7mer_hits"] for r in fr]
eff_luad = [r["luad_mean_eff"] for r in fr]
hits_lusc = [r["lusc_mean_7mer_hits"] for r in fr]
eff_lusc = [r["lusc_mean_eff"] for r in fr]

ax1.plot(hits_all, eff_all, "-o", color=PAL["navy"], lw=1.8, ms=4.8, markeredgecolor="white", markeredgewidth=0.5, label=f"All {N_HUBS} Hubs (Mean)", zorder=4)
ax1.plot(hits_luad, eff_luad, "--s", color=PAL["teal"], lw=1.25, ms=3.8, label="LUAD Top-5", zorder=3)
ax1.plot(hits_lusc, eff_lusc, ":^", color=PAL["amber"], lw=1.35, ms=4.0, label="LUSC Top-5", zorder=3)

offsets = {
    0.0: (-3.2, 0.0042), 0.1: (1.2, -0.0052), 0.2: (1.3, -0.0045),
    0.35: (1.6, -0.0018), 0.5: (1.4, -0.0045), 0.75: (1.2, -0.0028),
}
for r in fr:
    b = r["beta"]
    dx, dy = offsets[b]
    if b == 0.35:
        ax1.scatter([r["all_mean_7mer_hits"]], [r["all_mean_eff"]], s=95, facecolors="none", edgecolors=PAL["vermilion"], lw=1.6, zorder=5)
    ax1.annotate(f"β={b:.2f}", (r["all_mean_7mer_hits"], r["all_mean_eff"]),
                 xytext=(r["all_mean_7mer_hits"] + dx, r["all_mean_eff"] + dy),
                 fontsize=6.1, fontweight="bold" if b == 0.35 else "normal",
                 color=PAL["vermilion"] if b == 0.35 else PAL["ink"], zorder=6)

ax1.set_xlabel("Mean 7mer Hits (200 GTEx Lung Transcripts)")
ax1.set_ylabel("Mean Predicted Efficacy")
ax1.set_title("(a) Efficacy vs. Off-Target Frontier (447k nt)", loc="left", pad=7)
ax1.set_xlim(2.5, 34.5)
ax1.set_ylim(0.71, 0.808)
ax1.grid(color=PAL["grid"], lw=0.55, zorder=0)
ax1.legend(loc="lower right", fontsize=6.0, frameon=True, facecolor="white", edgecolor=PAL["grid"])

# Panel (b): Editorial Lollipop Chart of Seed-Duplex Tm (< 21.5 °C Safe Zone)
tm_rows = exp_c["top1_per_hub_beta035_200bg"]
tm_rows_sorted = sorted(tm_rows, key=lambda r: r["seed_tm_c"])
t_genes = [r["gene"] for r in tm_rows_sorted]
t_vals = [r["seed_tm_c"] for r in tm_rows_sorted]
yt = np.arange(len(t_genes))

xmin_tm = min(-11.5, min(t_vals) - 6.8)
ax2.axvspan(xmin_tm, 21.5, color="#F0FAF6", zorder=0)
ax2.axvline(0.0, color=PAL["muted"], lw=0.65, zorder=2)
ax2.axvline(21.5, color=PAL["vermilion"], linestyle="--", lw=1.1, zorder=2, label="siDirect 2.0 Safe Limit (21.5 °C)")

for i, (g, v) in enumerate(zip(t_genes, t_vals)):
    ax2.hlines(i, 0, v, color=PAL["teal"], lw=2.5, zorder=3)
    ax2.scatter([v], [i], color=PAL["teal"], s=36, edgecolor="white", lw=0.6, zorder=4)
    ax2.text(v - 1.1 if v > 15.0 else (max(v, 0.0) + 0.85 if v >= 0 else v - 0.85), i, f"{v:.1f} °C", va="center", ha="right" if v > 15.0 else ("left" if v >= 0 else "right"), fontsize=5.9, fontweight="bold", color=PAL["ink"], bbox=dict(facecolor="#F0FAF6", edgecolor="none", pad=0.25, alpha=0.92), zorder=5)

ax2.set_yticks(yt)
ax2.set_yticklabels(t_genes, fontweight="bold", fontsize=6.6)
ax2.invert_yaxis()
ax2.set_xlabel("Antisense 7-nt Seed-Duplex $T_m$ (°C)")
ax2.set_title(f"(b) Top-1 Lead Seed $T_m$ ({N_TM_SAFE}/{len(_tm)} < 21.5 °C)", loc="left", pad=7)
ax2.set_xlim(xmin_tm, 25.0)
ax2.grid(axis="x", color=PAL["grid"], lw=0.55, zorder=1)
ax2.tick_params(axis="y", length=0)
ax2.legend(loc="upper right", fontsize=5.7, frameon=True, facecolor="white", edgecolor=PAL["grid"])

plt.tight_layout(w_pad=1.4)
save_both(fig, "fig6_beta_frontier_tm")


# Update provenance sidecar
provenance = {
    "figure_conventions": [
        "Exact 7.16-inch double-column width, drawn at final size (no post hoc scaling)",
        "Vector PDF with embedded TrueType fonts (matplotlib pdf.fonttype=42)",
        "Okabe-Ito colorblind-safe palette; luminance tiers, marker shape and line style "
        "carry the encoding rather than black hatching",
        "Direct data labels in place of legends wherever a legend would be ambiguous",
    ],
    "design_upgrade": "Nature / Briefings in Bioinformatics editorial vector aesthetic: refined Okabe-Ito luminance palette, zero clunky black hatching, shadowed 4-pillar + 3-firewall architecture, lollipop CRISPR & Seed Tm panels, and clean direct annotations.",
    "venue_width_in": W_DBL,
    "output_format": "Vector PDF (pdf.fonttype=42 TrueType) + 300 DPI PNG previews",
    "figures": {
        "fig0_pipeline_architecture.pdf": {"source_artifacts": ["results/stage2_3_h1_results.json", "results/stage4_5_h2_results.json", "results/stage6_7_h3_results.json"]},
        "fig1_h1_cerna_ablation.pdf": {"source_artifacts": ["results/stage2_3_h1_results.json"]},
        "fig2_h2_pareto_hubs.pdf": {"source_artifacts": ["results/stage4_5_h2_results.json"]},
        "fig3_h3a_sirna_leakage.pdf": {"source_artifacts": ["results/stage6_7_h3_results.json", "results/expansion_stage7_utrome_tm.json"]},
        "fig4_h3b_offtarget_design.pdf": {"source_artifacts": ["results/stage6_7_h3_results.json"]},
        "fig5_km_depmap_validation.pdf": {"source_artifacts": ["results/expansion_km_sensitivity.json", "results/depmap_opentargets_hub_validation.json"]},
        "fig6_beta_frontier_tm.pdf": {"source_artifacts": ["results/expansion_stage7_utrome_tm.json"]},
    },
}
(FIG_DIR / "figure_provenance_sidecar.json").write_text(json.dumps(provenance, indent=2))
print("Updated figure_provenance_sidecar.json")
