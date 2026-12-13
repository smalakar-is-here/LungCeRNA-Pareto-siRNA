import csv
import json
import pathlib
import zipfile

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
RES = ROOT / "results"
MAN = ROOT / "manuscript_main_oup"  # read-only here
REV = BUILD / "reviews"
REV.mkdir(parents=True, exist_ok=True)
OUT = BUILD / "dist"
OUT.mkdir(parents=True, exist_ok=True)

h1 = json.load(open(RES / "stage2_3_h1_results.json"))
h2 = json.load(open(RES / "stage4_5_h2_results.json"))
h3 = json.load(open(RES / "stage6_7_h3_results.json"))
depmap = json.load(open(RES / "depmap_opentargets_hub_validation.json"))
exp_a = json.load(open(RES / "expansion_pathb_hyperedge.json"))
exp_b = json.load(open(RES / "expansion_km_sensitivity.json"))
exp_c = json.load(open(RES / "expansion_stage7_utrome_tm.json"))

# Every value below is read from the result JSONs. This file previously carried hardcoded
# numbers from an earlier run (LUAD external replication 38.0%, 5,472 candidates, 8/8 Tm
# leads, hubs IGF2BP3/TTLL4/USP42 that are no longer prioritized), which is the worst place
# for stale values: the whole purpose of this artifact is to be the authoritative link
# between a manuscript claim and the file that produced it.
_extra = RES / "depmap_opentargets_new_hubs.json"
if _extra.exists():
    depmap.update(json.load(open(_extra)))

pw = exp_a["pairwise_5fold_cv"]
hy = exp_a["hyperedge_3way_5fold_cv"]
pw_best = max(pw, key=lambda k: pw[k]["auroc_mean"])
hy_best = max(hy, key=lambda k: hy[k]["auroc_mean"])
km_tcga = exp_b["km_curves"]["TCGA_LUAD_OOF"]
km_g31 = exp_b["km_curves"]["GSE31210_LUAD"]
km_g30 = exp_b["km_curves"]["GSE30219_LUAD"]
taka3 = exp_c["taka_3fold_random_ctrl"]

_ab1 = {(r["subtype"], r["method"]): r for r in h1["h1_ablation"]}
_ab2 = {(r["subtype"], r["method"]): r for r in h2["h2_ablation"]}
_off = {r["subtype"]: r for r in h3["h3_offtarget_ablation"]}
_bench = {(r["dataset"], r["split"], r["model"]): r for r in h3["sirna_benchmarks"]}
ENS = "Ensemble (XGB+LGBM+RF+Ridge)"
PROP1 = "Proposed Dual-Path Stoich. Fusion"
PROP2 = "Proposed Pareto Multi-Obj (Eq. 3)"

_tm = exp_c["top1_per_hub_beta035_200bg"]
_n_safe = sum(1 for r in _tm if r["tm_safe_lt_21_5"])
_bf = {round(r["beta"], 2): r for r in exp_c["beta_frontier"]}
_b0, _b35 = _bf[0.0], _bf[0.35]
_sens = exp_b["pareto_weight_sensitivity"]
_sens_c = [r["ext_mean_c"] for r in _sens if r["ext_mean_c"] is not None]
_sens_j = [r["jaccard_vs_default"] for r in _sens if r["config"] != "Default (0.35, 0.40, 0.25)"]
_cs = [r for r in _sens if r["config"].startswith("Clinical-Safety")][0]
_sens_sq = exp_b.get("pareto_weight_sensitivity_lusc", [])
_sens_sq_c = [r["ext_mean_c"] for r in _sens_sq if r.get("ext_mean_c") is not None]

_hubs_luad = [h["gene"] for h in h2["top10_luad_hubs"][:5]]
_hubs_lusc = [h["gene"] for h in h2["top10_lusc_hubs"][:5]]
_dep = {g: depmap[g] for g in sorted(set(_hubs_luad) | set(_hubs_lusc)) if g in depmap}
_dep_str = "; ".join(
    f"{g} (Chronos {v['depmap_lung_median_chronos']:+.2f}, {v['depmap_pct_dependent_lt_neg05']:.1f}% dependent, OT {v['opentargets_lung_score']:.2f}"
    + (", pan-essential)" if v.get("is_pan_essential") else ")")
    for g, v in _dep.items()
)
_n_lines = next(iter(_dep.values()))["n_lung_cell_lines"] if _dep else 0

trace_rows = [
    ("Cohort_TCGA_LUAD", f"TCGA-LUAD paired tumors={h1['paired_tcga_luad']}, valid OS>0={km_tcga['n_total']} ({km_tcga['n_events']} events)", "scripts/main_study/01_fetch_tcga_full_cohorts.py", "data/tcga_luad_survival_complete.csv", "Table 1 & Section 2.1"),
    ("Cohort_TCGA_LUSC", f"TCGA-LUSC paired tumors={h1['paired_tcga_lusc']}; OS counts in data/tcga_lusc_survival_complete.csv (os_days>0 filter applied consistently to both subtypes)", "scripts/main_study/01_fetch_tcga_full_cohorts.py", "data/tcga_lusc_survival_complete.csv", "Table 1 & Section 2.1"),
    ("H1_PathB_Production_Learner", f"Path B production learner XGBoost, 5-fold edge-disjoint CV AUROC={h1['path_b_5fold_auroc']:.4f}, AUPR={h1['path_b_5fold_aupr']:.4f} ({exp_a['n_nodes']} nodes / {exp_a['n_pos_edges']} positive edges). Selected on the same folds it is scored on, so this is a model-selection estimate, not held out.", "scripts/main_study/03_stage2_3_cerna_h1.py; scripts/main_study/08_run_expansions.py", "results/stage2_3_h1_results.json; results/expansion_pathb_hyperedge.json", "Section 3.1 & Table 2"),
    ("H1_PathB_Pairwise_Benchmark", f"Pairwise link prediction, best of five: {pw_best} AUROC={pw[pw_best]['auroc_mean']:.4f}+/-{pw[pw_best]['auroc_std']:.4f}; best AUPR LogisticRegression={pw['LogisticRegression']['aupr_mean']:.4f}; LightGBM last at AUROC={pw['LightGBM']['auroc_mean']:.4f}", "scripts/main_study/08_run_expansions.py", "results/expansion_pathb_hyperedge.json", "Table 2, pairwise columns (these are the columns that feed S_B)"),
    ("H1_PathB_3Way_Hyperedge", f"Strict edge-disjoint 3-way (l,m,g) hyperedge 5-fold CV, best of five: {hy_best} AUROC={hy[hy_best]['auroc_mean']:.4f}, AUPR={hy[hy_best]['aupr_mean']:.4f} ({exp_a['n_hyperedges_pos']} Path-A+stoichiometry positives vs {exp_a['n_hyperedges_neg']} miRNA-matched negatives, all test legs removed)", "scripts/main_study/08_run_expansions.py", "results/expansion_pathb_hyperedge.json", "Table 2; standalone benchmark, does NOT feed S_B"),
    ("H1_LUAD_External_Rep", f"LUAD GSE31210 top-250: Proposed ext rep={_ab1[('LUAD', PROP1)]['ext_replication_pct']}% (Path A {_ab1[('LUAD', 'Path A Only (DB Intersection)')]['ext_replication_pct']}%, Path B {_ab1[('LUAD', 'Path B Only (Graph Link Pred.)')]['ext_replication_pct']}%, Naive {_ab1[('LUAD', 'Naive Correlation-Only ceRNA')]['ext_replication_pct']}%); in-cohort mechanistic compliance={_ab1[('LUAD', PROP1)]['stoich_plausible_pct']}% (Naive {_ab1[('LUAD', 'Naive Correlation-Only ceRNA')]['stoich_plausible_pct']}%)", "scripts/main_study/03_stage2_3_cerna_h1.py", "results/stage2_3_h1_results.json", "Table 3 & Fig. 1. Compliance is partly circular for the Proposed method: 3 of its 4 conditions also raise C_fused."),
    ("H1_LUSC_External_Rep", f"LUSC GSE30219 top-250: Proposed ext rep={_ab1[('LUSC', PROP1)]['ext_replication_pct']}% (Path A {_ab1[('LUSC', 'Path A Only (DB Intersection)')]['ext_replication_pct']}%, Path B {_ab1[('LUSC', 'Path B Only (Graph Link Pred.)')]['ext_replication_pct']}%, Naive {_ab1[('LUSC', 'Naive Correlation-Only ceRNA')]['ext_replication_pct']}%); in-cohort mechanistic compliance={_ab1[('LUSC', PROP1)]['stoich_plausible_pct']}%", "scripts/main_study/03_stage2_3_cerna_h1.py", "results/stage2_3_h1_results.json", "Table 3 & Fig. 1"),
    ("H2_LUAD_Pareto_Survival", f"LUAD Proposed Pareto TCGA-CV C={_ab2[('LUAD', PROP2)]['tcga_5fold_cindex']:.4f}, Ext-GEO mean C={_ab2[('LUAD', PROP2)]['ext_mean_cindex']:.4f}, GTEx median={_ab2[('LUAD', PROP2)]['gtex_median_normal_tpm']} TPM, GSE19188 LFC={_ab2[('LUAD', PROP2)]['geo19188_mean_lfc']:+.3f}", "scripts/main_study/04_stage4_5_pareto_hubs_h2.py", "results/stage4_5_h2_results.json", "Table 4 & Fig. 2. H2 supported in LUAD."),
    ("H2_LUSC_Pareto_NOT_Supported", f"LUSC Proposed Pareto TCGA-CV C={_ab2[('LUSC', PROP2)]['tcga_5fold_cindex']:.4f} (below chance), Ext-GEO mean C={_ab2[('LUSC', PROP2)]['ext_mean_cindex']:.4f}, which is BELOW survival-only ({_ab2[('LUSC', 'Single-Obj Survival Cox Only')]['ext_mean_cindex']:.4f}) and topology-only ({_ab2[('LUSC', 'Topological Hubs Only')]['ext_mean_cindex']:.4f}). Safety objective met: GTEx median={_ab2[('LUSC', PROP2)]['gtex_median_normal_tpm']} TPM vs {_ab2[('LUSC', 'Single-Obj Survival Cox Only')]['gtex_median_normal_tpm']} survival-only.", "scripts/main_study/04_stage4_5_pareto_hubs_h2.py", "results/stage4_5_h2_results.json", "Table 4. H2 NOT supported in LUSC; stated as such in Abstract, Results, Key Points and Conclusion."),
    ("H2_KM_Stratification", f"LUAD KM, inside-fold TCGA-OOF HR={km_tcga['hr_high_vs_low']:.2f} (p={km_tcga['logrank_p']:.2e}); GSE31210 HR={km_g31['hr_high_vs_low']:.2f} (p={km_g31['logrank_p']:.4f}); GSE30219-LUAD n={km_g30['n_total']} HR={km_g30['hr_high_vs_low']:.2f} (p={km_g30['logrank_p']:.2e})", "scripts/main_study/08_run_expansions.py", "results/expansion_km_sensitivity.json", "Fig. 5A-C"),
    ("H2_Pareto_Weight_Sensitivity", f"LUAD, {len(_sens)} weight configs: Ext-mean C={min(_sens_c):.4f}-{max(_sens_c):.4f}, Jaccard vs default={min(_sens_j):.2f}-{max(_sens_j):.2f}, Clinical-Safety GTEx={_cs['gtex_median_tpm']} TPM at C={_cs['ext_mean_c']:.4f}" + (f". LUSC, same {len(_sens_sq)} configs: Ext-mean C={min(_sens_sq_c):.4f}-{max(_sens_sq_c):.4f}, so no weighting rescues LUSC survival concordance." if _sens_sq_c else ""), "scripts/main_study/08_run_expansions.py", "results/expansion_km_sensitivity.json", "Section 3.2"),
    ("H2_DepMap_OpenTargets", f"{_n_lines} lung lines: {_dep_str}", "scripts/main_study/10_depmap_opentargets_validation.py (live DepMap + Open Targets GraphQL)", "results/depmap_opentargets_hub_validation.json; results/depmap_opentargets_new_hubs.json", "Table 5 & Fig. 5D"),
    ("H3a_siRNA_Leakage", f"Taka random 5-fold ensemble PCC={_bench[('Taka', 'Random 5-Fold CV', ENS)]['pcc']:.4f} vs 15-mer locus-grouped PCC={_bench[('Taka', 'Target-mRNA Grouped CV', ENS)]['pcc']:.4f} (delta={_bench[('Taka', 'Target-mRNA Grouped CV', ENS)]['pcc'] - _bench[('Taka', 'Random 5-Fold CV', ENS)]['pcc']:+.4f}); size-matched 3-fold random control PCC={taka3['pcc']:.4f} (AUROC={taka3['auroc']:.4f}), which separates fold-count from locus grouping; Hu_2431->MixSet PCC={_bench[('Hu_2431 -> MixSet', 'Cross-Dataset Zero-Shot', ENS)]['pcc']:.4f}; Hu_2431->Taka PCC={_bench[('Hu_2431 -> Taka', 'Cross-Dataset Zero-Shot', ENS)]['pcc']:.4f}", "scripts/main_study/05_stage6_7_sirna_h3.py; scripts/main_study/08_run_expansions.py", "results/stage6_7_h3_results.json; results/expansion_stage7_utrome_tm.json", "Table 6 & Fig. 3"),
    ("H3b_40bg_OffTarget", f"{h3['n_bg_lung_transcripts']} GTEx lung pseudo-3'-UTR background, beta=0.35: LUAD -{_off['LUAD']['seed_7mer_reduction_pct']}% 7mer (-{_off['LUAD']['roff_reduction_pct']}% Roff, {_off['LUAD']['eff_delta_pct_pts']:+.2f} pp efficacy), LUSC -{_off['LUSC']['seed_7mer_reduction_pct']}% 7mer (-{_off['LUSC']['roff_reduction_pct']}% Roff, {_off['LUSC']['eff_delta_pct_pts']:+.2f} pp)", "scripts/main_study/05_stage6_7_sirna_h3.py", "results/stage6_7_h3_results.json", "Fig. 4"),
    ("H3b_200bg_Frontier_Tm", f"{exp_c['n_bg_transcripts']} GTEx lung transcripts ({exp_c['total_bg_nt']:,} nt), {exp_c['total_screened_candidates']:,} unique candidates. beta=0.35 vs 0.00: 7mer hits {_b0['all_mean_7mer_hits']}->{_b35['all_mean_7mer_hits']} ({100.0 * (1 - _b35['all_mean_7mer_hits'] / _b0['all_mean_7mer_hits']):.1f}% reduction), Roff {_b0['all_mean_roff_raw']}->{_b35['all_mean_roff_raw']}, efficacy {_b0['all_mean_eff']:.4f}->{_b35['all_mean_eff']:.4f}; {_b35['all_pct_tm_under_21_5']}% of top-5 and {_n_safe}/{len(_tm)} top-1 Tm-filtered leads < 21.5C (siDirect 2.0)", "scripts/main_study/08_run_expansions.py", "results/expansion_stage7_utrome_tm.json", "Section 3.3, Table 7 & Fig. 6. Table 7 reports this single 200-background lead set only."),
]

with open(RES / "Main_Paper_Claim_Evidence_Traceability.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["Claim_ID", "Verified_Manuscript_Claim_and_Values", "Generating_Script", "Primary_Artifact_Path", "Manuscript_Location_and_Notes"])
    w.writerows(trace_rows)

with open(RES / "Main_Paper_Claim_Evidence_Traceability.json", "w") as f:
    json.dump([dict(zip(["claim_id", "claim", "script", "artifact", "location"], r)) for r in trace_rows], f, indent=2)

# The previous version of this script wrote build/reviews/AStar_Peer_Review_and_Revision_Report.md
# from hardcoded values belonging to a superseded run, under headings that asserted each one
# was "verified". That is not safe to regenerate: it would restate numbers that no longer
# hold as though they had been checked. The living record of what was reviewed, what was
# verified and what changed is the campaign log, which is written by hand as work happens.
(REV / "AStar_Peer_Review_and_Revision_Report.md").write_text(
    "# Review and revision record\n\n"
    "This file is no longer generated from code. It previously restated hardcoded values\n"
    "from an earlier run as verified findings, which went stale silently.\n\n"
    "The authoritative record is:\n\n"
    "- `04_experiments/reproducibility_campaign_uiu/CAMPAIGN_LOG.md` for every run, what it\n"
    "  changed, and which claims were weakened or withdrawn as a result.\n"
    "- `results/Main_Paper_Claim_Evidence_Traceability.csv` for claim-to-artifact mapping,\n"
    "  which this script regenerates with every value read from the result JSONs.\n"
    "- `decisions.md` for the reasoning behind each reporting decision.\n"
)

# Copy the final PDF for distribution, if a built manuscript is present. This is optional:
# the manuscript sources live outside this repository by design, so a missing PDF is not an
# error here.
src_pdf = MAN / "Main_Paper_Lung_ceRNA_Pareto_siRNA.pdf"
if src_pdf.exists():
    (OUT / "Main_Paper_Lung_ceRNA_Pareto_siRNA_AStar_Final.pdf").write_bytes(src_pdf.read_bytes())
    print(f"  Copied final PDF to {OUT}")
else:
    print(f"  No built manuscript PDF at {src_pdf}; skipping the distribution copy.")

print(f"Wrote {len(trace_rows)} traceability rows to results/Main_Paper_Claim_Evidence_Traceability.csv and .json")
