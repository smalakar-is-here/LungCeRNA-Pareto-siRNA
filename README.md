# LungCeRNA-Pareto-siRNA

[![License: MIT](https://img.shields.io/badge/License-MIT-2E7D32.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](requirements.txt)

**Stoichiometry-aware competing endogenous RNA networks and Pareto hub prioritization for lung cancer siRNA design**

- **Authors:** Swagotam Malakar (United International University, Dhaka)*, Abhijit Kumar Ghosh (BRAC University, Dhaka), and Sanzed Alam (United International University, Dhaka)*

## Overview

This repository provides the reproducible seven-stage computational protocol and reported result tables for subtype-specific competing endogenous RNA (ceRNA) network inference, multi-objective Pareto hub prioritization, and lung-specific small interfering RNA (siRNA) off-target optimization in non-small cell lung cancer (TCGA-LUAD, `n = 510`; TCGA-LUSC, `n = 485`).

1. **Dual-Path Stoichiometry-Aware ceRNA Inference (H1):** Fuses AGO-CLIP (ENCORI) and miRDB v6 interaction graphs with a 5-fold edge-disjoint XGBoost link predictor (pairwise AUROC `0.8123`, AUPR `0.8646`; standalone 3-way hyperedge AUROC `0.9557` LightGBM / `0.9503` XGBoost) under subtype-specific stoichiometric weighting, raising external GEO triplet replication 2.5-fold over Path A in LUAD (`45.2%` vs. `18.4%`) and 13.7-fold in LUSC (`16.4%` vs. `1.2%`), with `76.4%` (LUAD) and `84.4%` (LUSC) in-cohort mechanistic compliance.
2. **Leakage-Free Multi-Objective Pareto Hub Prioritization (H2):** Patient-grouped 5-fold CV on TCGA-LUAD and TCGA-LUSC with zero-shot external validation across `GSE31210`, `GSE30219`, and `GSE19188`, GTEx v8 normal-lung safety filtering, and DepMap CRISPR / Open Targets verification (`TCGA-LUAD CV C = 0.6270`, `Ext-GEO Mean C = 0.7079`, `3.2x` lower normal-lung TPM than survival-only selection: `3.74` vs. `11.83` TPM; LUSC external C `<= 0.55` across all strategies).
3. **Locus-Grouped siRNA Efficacy and Off-Target Optimization (H3):** Audits `3,535` experimental knockdown assays (`Hu_2431`, `MixSet`, `Taka`) under 15-mer locus-grouped CV (exposing `-0.0503` PCC target-mRNA leakage on `Taka` vs. random 5-fold splits, and `-0.0315` vs. a size-matched 3-fold random control) and jointly optimizes potency against `200` GTEx v8 normal-lung transcripts across `7,112` unique Ensembl GRCh38 candidates (`8,738` subtype-hub evaluations; `-70.3%` 7mer hits at `beta = 0.35`, with `7/7` top-1 leads below the `siDirect 2.0` `21.5 °C` seed-duplex melting threshold).

## Repository Structure

```text
LungCeRNA-Pareto-siRNA/
├── README.md
├── LICENSE
├── requirements.txt
├── .gitignore
├── scripts/
│   └── main_study/           # Stages 1-7 data prep, H1-H3 models, sensitivity analyses & figure scripts
├── results/                  # Reported JSON/CSV outputs & claim-evidence traceability
├── data/                     # (local, git-ignored) public input datasets & intermediate tables
└── build/                    # (local, git-ignored) regenerated figures & macros
```

All scripts resolve paths relative to the repository root and run on standard multi-core CPUs (no GPU required).

## Setup and Reproduction

```bash
git clone https://github.com/smalakar-is-here/LungCeRNA-Pareto-siRNA.git
cd LungCeRNA-Pareto-siRNA
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### 1. Public Input Data (`data/`)

Raw public datasets are not redistributed in this repository. Place the following files under `data/` before running the pipeline:

| Path under `data/` | Source |
|---|---|
| `project_data/01_tcga_luad_lusc/tcga_{luad,lusc}_rnaseq_star_counts_gdc_manifest.tsv`, `tcga_{luad,lusc}_mirnaseq_counts_gdc_manifest.tsv`, `tcga_{luad,lusc}_clinical_survival.csv` | NCI GDC (TCGA-LUAD, TCGA-LUSC) |
| `GSE31210_series_matrix.txt.gz`, `GSE30219_series_matrix.txt.gz`, `project_data_extended/02_geo_cohorts/GSE19188_series_matrix.txt.gz`, `GPL570_annot.tsv.gz` | NCBI GEO |
| `GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz` | GTEx Portal v8 |
| `project_data/05_gene_annotations/hgnc_human_mrna_lncrna_mirna_annotations.tsv` | HGNC |
| `project_data_extended/03_cerna_interaction_dbs/miRDB_v6_human_score85plus.tsv.gz` | miRDB v6 (score >= 85) |
| `project_data_extended/03_cerna_interaction_dbs/encori_starbase_lung_lncrna_mirna_clip.tsv` | ENCORI / starBase AGO-CLIP |
| `project_data/04_sirna_benchmarks/OligoFormer_{Hu_2431,Mix,Taka}.csv` | OligoFormer benchmark release |

`01_fetch_tcga_full_cohorts.py` downloads TCGA expression files from the NCI GDC API using the manifests above. Stage 7 queries the Ensembl GRCh38 REST API and caches sequences in `data/ensembl_utrome_200.json`.

### 2. Execution Order

```bash
python3 scripts/main_study/01_fetch_tcga_full_cohorts.py
python3 scripts/main_study/02_prepare_geo_gtex_dbs.py
python3 scripts/main_study/03_stage2_3_cerna_h1.py
python3 scripts/main_study/04_stage4_5_pareto_hubs_h2.py
python3 scripts/main_study/05_stage6_7_sirna_h3.py
python3 scripts/main_study/08_run_expansions.py
python3 scripts/main_study/10_depmap_opentargets_validation.py
python3 scripts/main_study/12_regenerate_final_figures.py
```

Outputs are written to `results/` (use `git diff results/` to compare a fresh run against the committed tables). `10_depmap_opentargets_validation.py` queries the Open Targets Platform v4 GraphQL API for the seven unique prioritized hubs (`CCNE1`, `CHEK1`, `KIF23`, `SALL4`, `TFAP2A`, `USP31`, `WNK3`); committed snapshots (`results/depmap_opentargets_hub_validation.json` and `results/depmap_opentargets_new_hubs.json`) reflect Open Targets data version 26.09. Helper scripts `06_generate_figures_and_macros.py`, `07_generate_main_paper_latex.py`, `09_generate_expanded_figures_and_macros.py`, and `11_update_traceability_and_package.py` write only to `build/`.

## License

Released under the [MIT License](LICENSE).
