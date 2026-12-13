import json
import pathlib
import shutil

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
RES = ROOT / "results"
MS = BUILD / "manuscript"  # never overwrites the committed manuscript_main_oup/
MS.mkdir(parents=True, exist_ok=True)
SLR_BUILD = ROOT / "manuscript_slr_oup"

shutil.copy(SLR_BUILD / "slr_references_audited.bib", MS / "slr_references_audited.bib")
(MS / "figures").mkdir(exist_ok=True)
for fp in (BUILD / "figures").glob("*.png"):
    shutil.copy(fp, MS / "figures" / fp.name)

h1 = json.load(open(RES / "stage2_3_h1_results.json"))
h2 = json.load(open(RES / "stage4_5_h2_results.json"))
h3 = json.load(open(RES / "stage6_7_h3_results.json"))

def bold_if(val, flag):
    return ("\\textbf{" + val + "}") if flag else val

t2_rows = []
for r in h1["h1_ablation"]:
    is_p = "Proposed" in r["method"]
    ext_c = "GSE31210 ($n=226$)" if r["subtype"] == "LUAD" else "GSE30219 ($n=61$)"
    s_rep = f"{r['ext_replication_pct']:.1f}\\" + "%"
    s_rho = f"{r['ext_mean_rho']:+.4f}"
    s_st = f"{r['stoich_plausible_pct']:.1f}\\" + "%"
    t2_rows.append(f"{bold_if(r['subtype'], is_p)} & {bold_if(r['method'], is_p)} & {ext_c} & {bold_if(s_rep, is_p)} & {bold_if(s_rho, is_p)} & {bold_if(s_st, is_p)} \\\\")
t2_body = "\n".join(t2_rows)

t3_rows = []
for r in h2["h2_ablation"]:
    is_p = "Proposed" in r["method"]
    c_cv = f"{r['tcga_5fold_cindex']:.4f}"
    c_ex = f"{r['ext_mean_cindex']:.4f}"
    c_gt = f"{r['gtex_median_normal_tpm']:.2f}"
    c_lf = f"{r['geo19188_mean_lfc']:+.3f}"
    t3_rows.append(f"{bold_if(r['subtype'], is_p)} & {bold_if(r['method'], is_p)} & {bold_if(c_cv, is_p)} & {bold_if(c_ex, is_p)} & {bold_if(c_gt, is_p)} & {bold_if(c_lf, is_p)} \\\\")
t3_body = "\n".join(t3_rows)

t4_rows = []
for sub_lbl, hlist in [("LUAD", h2["top10_luad_hubs"][:5]), ("LUSC", h2["top10_lusc_hubs"][:5])]:
    for h in hlist:
        p_str = "$<0.0001$" if h["tcga_cox_p"] < 0.0001 else f"{h['tcga_cox_p']:.4f}"
        axis_tex = h["top_cerna_axis"].replace("_", "\\_")
        t4_rows.append(f"{sub_lbl} & \\textit{{{h['gene']}}} & {axis_tex} & {h['tcga_hr']:.2f} ({p_str}) & {h['tcga_lfc']:+.2f} & {h['gtex_lung_tpm']:.1f} & {h['H_pareto']:.3f} \\\\")
t4_body = "\n".join(t4_rows)

t5_rows = []
ens_only = [r for r in h3["sirna_benchmarks"] if "Ensemble" in r["model"]]
for r in ens_only:
    ds = r["dataset"].replace("_", "\\_").replace("->", "$\\to$")
    grp_str = f"{r['n_groups']}" if r["n_groups"] > 0 else "Disjoint"
    is_g = "Grouped" in r["split"] or "Cross" in r["split"]
    s_pcc = f"{r['pcc']:.4f}"
    s_spcc = f"{r['spcc']:.4f}"
    s_auc = f"{r['auroc']:.4f}"
    s_rmse = f"{r['rmse']:.4f}"
    t5_rows.append(f"{ds} & {r['n']:,} & {grp_str} & {bold_if(r['split'], is_g)} & {bold_if(s_pcc, is_g)} & {bold_if(s_spcc, is_g)} & {bold_if(s_auc, is_g)} & {bold_if(s_rmse, is_g)} \\\\")
t5_body = "\n".join(t5_rows)

t6_rows = []
for r in h3["top_designed_sirnas"]:
    t6_rows.append(f"{r['subtype']} & \\textit{{{r['gene']}}} & \\texttt{{{r['ensembl_transcript']}}} & \\texttt{{{r['guide_5to3']}}} & {r['gc_pct']:.1f}\\% & {r['pred_efficacy']:.3f} & {r['lung_7mer_offtargets']} (vs.\\ {r['eff_only_7mer_offtargets']}) & {r['U_pareto']:.3f} \\\\")
t6_body = "\n".join(t6_rows)

tex = r"""\documentclass[10pt,a4paper,twocolumn]{article}

\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{mathptmx}
\usepackage[scaled=0.92]{helvet}
\usepackage[a4paper,top=21mm,bottom=19mm,left=16mm,right=16mm,columnsep=6.5mm,headheight=19pt]{geometry}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage{booktabs}
\usepackage{tabularx}
\usepackage{array}
\usepackage{multirow}
\usepackage{xcolor}
\usepackage{colortbl}
\usepackage{fancyhdr}
\usepackage{titlesec}
\usepackage{caption}
\usepackage{microtype}
\usepackage{stfloats}
\usepackage{flushend}
\usepackage{placeins}
\usepackage[numbers,sort&compress]{natbib}
\usepackage[colorlinks=true,linkcolor=oupnavy,citecolor=oupnavy,urlcolor=oupnavy]{hyperref}

\definecolor{oupnavy}{RGB}{0,51,102}
\definecolor{oupgray}{RGB}{90,100,115}
\definecolor{oupbg}{RGB}{242,246,251}
\definecolor{ouprule}{RGB}{180,196,216}

\hypersetup{
  pdftitle={Stoichiometry-aware competing endogenous RNA networks and Pareto hub prioritization for lung cancer siRNA design},
  pdfauthor={Swagotam Malakar, Abhijit Kumar Ghosh, Sanzed Alam},
  pdfsubject={Original Research Paper - Lung Cancer ceRNA, Pareto Hub Prioritization, and siRNA Design},
  pdfkeywords={non-small cell lung cancer, competing endogenous RNA, graph link prediction, Pareto hub prioritization, therapeutic siRNA, off-target optimization}
}

\titleformat{\section}{\sffamily\normalsize\bfseries\color{oupnavy}}{\thesection.}{0.5em}{}[\vspace{-4pt}\color{ouprule}\rule{\linewidth}{0.5pt}]
\titleformat{\subsection}{\sffamily\small\bfseries\color{oupnavy!90!black}}{\thesubsection}{0.5em}{}
\titlespacing*{\section}{0pt}{10pt}{5pt}
\titlespacing*{\subsection}{0pt}{7pt}{3pt}

\captionsetup{
  font={small,sf},
  labelfont={bf,color=oupnavy},
  labelsep=period,
  skip=4pt
}

\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\sffamily\footnotesize\color{oupgray}Malakar \textit{et al.}}
\fancyhead[R]{\sffamily\footnotesize\color{oupgray}Original Research Preprint}
\fancyfoot[C]{\sffamily\footnotesize\color{oupgray}\thepage}
\renewcommand{\headrulewidth}{0.4pt}
\renewcommand{\headrule}{\hbox to\headwidth{\color{ouprule}\leaders\hrule height \headrulewidth\hfill}}

\fancypagestyle{firstpage}{%
  \fancyhf{}%
  \renewcommand{\headrulewidth}{0pt}%
  \fancyfoot[L]{\sffamily\scriptsize\color{oupgray}Experimental Build: December 10, 2026}%
  \fancyfoot[R]{\sffamily\scriptsize\color{oupgray}\thepage}%
}

\newcolumntype{L}{>{\raggedright\arraybackslash}X}
\input{main_numbers.tex}

\begin{document}

\twocolumn[
  \begin{@twocolumnfalse}
    {\sffamily\footnotesize\bfseries\color{oupnavy}ORIGINAL RESEARCH ARTICLE\hfill\normalfont Preprint Manuscript}\par\vspace{2pt}
    {\color{oupnavy}\hrule height 1.2pt}\vspace{8pt}

    {\sffamily\Large\bfseries\color{oupnavy}\raggedright
      Stoichiometry-aware competing endogenous RNA networks and Pareto hub prioritization for lung cancer siRNA design\par}
    \vspace{8pt}

    {\sffamily\normalsize\textbf{Swagotam Malakar}$^{1,*}$, \textbf{Abhijit Kumar Ghosh}$^{2}$, and \textbf{Sanzed Alam}$^{1,*}$}\par\vspace{4pt}
    {\sffamily\footnotesize\color{oupgray}
      $^{1}$United International University, Dhaka, Bangladesh \quad
      $^{2}$European University of Bangladesh, Dhaka, Bangladesh\par\vspace{2pt}
      $^{*}$Corresponding authors. E-mail: \texttt{swagotam.cs@gmail.com}; \texttt{sanzed@bge.uiu.ac.bd} \quad|\quad Co-author: \texttt{abhijit@eub.edu.bd}\par
    }\vspace{8pt}

    \noindent\colorbox{oupbg}{%
      \parbox{\dimexpr\linewidth-2\fboxsep\relax}{%
        \vspace{4pt}
        {\sffamily\small\bfseries\color{oupnavy}Abstract}\\[3pt]
        \small
        Non-small cell lung cancer (NSCLC) comprises molecularly distinct lung adenocarcinoma (LUAD) and lung squamous cell carcinoma (LUSC) subtypes, yet computational competing endogenous RNA (ceRNA) inference, prognostic hub gene prioritization, and therapeutic small interfering RNA (siRNA) design remain disconnected silos. We present and empirically validate a unified, leakage-free seven-stage computational framework spanning paired TCGA-LUAD ($n = \NPairedLUAD{}$) and TCGA-LUSC ($n = \NPairedLUSC{}$) transcriptomes, three independent GEO validation cohorts (\texttt{GSE31210}, \texttt{GSE30219}, \texttt{GSE19188}), GTEx v8 normal-lung expression, AGO-CLIP/miRDB interaction networks, and \NSiRNAAssays{} experimental siRNA knockdown assays. First, fusing AGO-CLIP/miRDB databases with a 5-fold edge-disjoint heterogeneous graph link predictor (AUROC = \PathBAUROC{}, AUPR = \PathBAUPR{}) under subtype-specific stoichiometric weighting doubles external GEO triplet replication in LUAD (\LUADRepProp{} vs.\ \LUADRepPathA{} for database intersection) while raising biological stoichiometric and negative miRNA mediation plausibility to \LUADStoichProp{} (vs.\ \LUADStoichNaive{} for naive correlation). Second, patient-grouped multi-objective Pareto hub prioritization achieves the highest leakage-free TCGA-LUAD cross-validation C-index (\LUADCVProp{}), strong zero-shot external GEO survival concordance (\LUADExtProp{}), and 2.0-fold lower normal-lung expression (\LUADGTExProp{} vs.\ \LUADGTExCox{} TPM for survival-only selection), identifying actionable oncogenic hubs including \textit{TFAP2A}, \textit{CHEK1}, \textit{KIF23}, \textit{SALL4}, \textit{IGF2BP3} (LUAD) and \textit{CCNE1}, \textit{TFAP2A}, \textit{SALL4} (LUSC). Third, auditing \NSiRNAAssays{} siRNAs under 15-mer locus-grouped and cross-dataset validation exposes target-mRNA leakage, and joint efficacy-specificity optimization across \NSiRNAScreened{} Ensembl GRCh38 candidates cuts normal-lung 3'-UTR 7mer seed off-targets by \LUADSeedRed{} in LUAD and \LUSCSeedRed{} in LUSC with under 2 percentage points of efficacy trade-off.
        \\[5pt]
        {\sffamily\footnotesize\textbf{\color{oupnavy}Keywords:} non-small cell lung cancer; competing endogenous RNA; heterogeneous graph link prediction; Pareto hub prioritization; therapeutic siRNA; off-target optimization}
        \vspace{4pt}
      }%
    }
    \vspace{12pt}
  \end{@twocolumnfalse}
]
\thispagestyle{firstpage}

% ============================================================================
\section{Introduction}
\label{sec:intro}

Lung cancer remains the leading cause of global cancer mortality, accounting for approximately 2.5 million new cases and 1.8 million deaths annually, with non-small cell lung cancer (NSCLC) representing nearly 85\% of diagnoses \cite{GLOBOCAN2022}. Within NSCLC, lung adenocarcinoma (LUAD) and lung squamous cell carcinoma (LUSC) arise from distinct cellular lineages, harbor divergent driver mutations, and exhibit contrasting clinical survival predictability \cite{DATA01,DATA02}. While small-molecule inhibitors targeting \textit{EGFR}, \textit{ALK}, and \textit{MET} have transformed biomarker-selected LUAD care, acquired drug resistance and historically undruggable transcription factors or cell-cycle regulators continue to drive poor five-year survival, particularly in LUSC.

Small interfering RNA (siRNA) therapeutics provide sequence-programmable post-transcriptional silencing of oncogenic mRNAs independently of protein binding-pocket druggability \cite{SI07,NEW38}. In parallel, competing endogenous RNA (ceRNA) network analysis has revealed how long non-coding RNAs (lncRNAs) derepress oncogenic mRNAs by sequestering shared microRNAs (miRNAs) \cite{CE02,CE03,CE04}. Despite mature advances within each discipline, current bioinformatics workflows remain fragmented into three isolated stages. First, clinical lung ceRNA analyses routinely intersect differentially expressed genes with static databases such as ENCORI/starBase \cite{DB03} and miRDB \cite{DB06} using correlation thresholds alone, ignoring quantitative kinetic boundary conditions that require comparable competitor-to-target abundance and intermediate miRNA expression \cite{CE03,CE04,NEW20}. Second, hub gene prioritization pipelines often perform differential expression or univariate Cox screening across an entire TCGA cohort prior to cross-validation, introducing feature-selection leakage and selecting pan-essential or normal-lung housekeeping transcripts with narrow therapeutic windows \cite{TRIPODAI2024}. Third, computational siRNA efficacy predictors \cite{SI01,SI03,SI04} are frequently evaluated under random $k$-fold splits that leak overlapping target-mRNA windows between training and test folds, and rarely integrate upstream subtype-specific ceRNA hub selection with lung-transcriptome 3'-UTR seed off-target filtering \cite{SI15,SI14,NEW19}.

To bridge these three gaps in a single reproducible study, we implement and empirically test a unified seven-stage computational framework separately for LUAD and LUSC. Specifically, we test three falsifiable hypotheses across real multi-cohort clinical and experimental data:
\begin{itemize}
  \setlength{\itemsep}{2pt}\setlength{\parskip}{0pt}
  \item \textbf{H1 (Stoichiometry-Aware Dual-Path ceRNA Inference):} Fusing experimental AGO-CLIP/miRDB interaction evidence (Path A) with an edge-disjoint heterogeneous graph link predictor (Path B) under subtype-specific stoichiometric weighting improves external GEO triplet reproducibility and biological miRNA-mediation plausibility over single-path or naive correlation-only baselines.
  \item \textbf{H2 (Leakage-Free Pareto Hub Prioritization):} Multi-objective Pareto prioritization jointly optimizing ceRNA centrality, oncogenic hazard, tumor overexpression, and GTEx normal-lung safety under patient-grouped cross-validation achieves superior or matched external survival concordance while substantially reducing normal-lung expression toxicity relative to single-objective hubs.
  \item \textbf{H3 (Leakage-Free siRNA Efficacy and Lung Off-Target Design):} Locus-grouped cross-validation exposes target-mRNA leakage on tiled siRNA benchmarks, and joint efficacy-specificity optimization across real human Ensembl transcripts substantially reduces normal-lung 3'-UTR 7mer seed off-targets with negligible loss in predicted knockdown potency.
\end{itemize}

% ============================================================================
\section{Materials and Methods}
\label{sec:methods}

\subsection{Multi-Cohort Genomic, Interaction, and siRNA Datasets}
\label{sec:data}

Table~\ref{tab:datasets} summarizes all primary biological datasets assembled for this study. Full-cohort RNA-seq STAR-TPM profiles (36,814 protein-coding and lncRNA transcripts), paired miRNA-seq RPM profiles (1,881 miRNAs), and complete clinical overall survival (OS) records were retrieved from the NCI Genomic Data Commons (GDC) for TCGA-LUAD ($n = \NPairedLUAD{}$ paired primary tumors, 497 with valid OS $>0$ days and 180 death events; 59 solid tissue normals) and TCGA-LUSC ($n = \NPairedLUSC{}$ paired primary tumors, 478 with valid OS $>0$ days and 204 death events; 51 solid tissue normals) \cite{DATA01,DATA02,DATA03}.

\begin{table*}[!t]
\centering
\caption{Summary of multi-cohort transcriptomic, interaction, normal-tissue safety, and experimental siRNA datasets used across Stages 1--7.}
\label{tab:datasets}
\scriptsize
\begin{tabularx}{\linewidth}{@{}llLl@{}}
\toprule
\textbf{Pipeline Stage} & \textbf{Resource / Cohort} & \textbf{Sample Size and Molecular Scope} & \textbf{Analytical Role} \\
\midrule
Stage 1 (Discovery) & TCGA-LUAD (NCI GDC) \cite{DATA01} & \NPairedLUAD{} paired tumors (497 OS, 180 events), 59 normals; 36,814 genes, 1,881 miRNAs & LUAD ceRNA stoichiometry \& Cox CV \\
Stage 1 (Discovery) & TCGA-LUSC (NCI GDC) \cite{DATA02} & \NPairedLUSC{} paired tumors (478 OS, 204 events), 51 normals; 36,814 genes, 1,881 miRNAs & LUSC ceRNA stoichiometry \& Cox CV \\
Stages 3 \& 5 (Ext.\ Val.) & GEO \texttt{GSE31210} \cite{DATA08} & 226 primary LUAD tumors (35 OS events), 21,755 genes (GPL570) & External LUAD H1 \& H2 validation \\
Stages 3 \& 5 (Ext.\ Val.) & GEO \texttt{GSE30219} \cite{DATA04} & 85 LUAD + 61 LUSC tumors with OS, 21,755 genes (GPL570) & External LUAD/LUSC H1 \& H2 val. \\
Stage 5 (Ext.\ Val.) & GEO \texttt{GSE19188} \cite{DATA04} & 156 NSCLC tumors (LUAD/LUSC) + healthy lung controls (GPL570) & External LFC \& LUSC OS validation \\
Stages 5 \& 7 (Safety) & GTEx v8 Normal Lung & 54,592 genes median TPM; top 40 normal-lung cDNAs (55,853 nt) & Normal-lung safety \& 3'-UTR bg. \\
Stage 2 (Path A/B) & ENCORI + miRDB v6 \cite{DB03,DB06} & 2,107 AGO-CLIP lncRNA--miRNA pairs; 218,420 miRDB pairs ($\ge 85$) & Dual-path ceRNA graph \& triplets \\
Stage 6 (siRNA ML) & \texttt{Hu\_2431}, \texttt{MixSet}, \texttt{Taka} \cite{SI03} & \NSiRNAAssays{} experimental knockdown assays (2,361 + 472 + 702) & Leakage audit \& efficacy ensemble \\
Stage 7 (Design) & Ensembl GRCh38 cDNA & 8 canonical hub transcripts (\NSiRNAScreened{} candidate 19-nt duplexes) & End-to-end therapeutic siRNA design \\
\bottomrule
\end{tabularx}
\end{table*}

Three independent Affymetrix HG-U133 Plus 2.0 (GPL570) lung cancer cohorts were retrieved from NCBI GEO \cite{DATA04}: \texttt{GSE31210} ($n=226$ primary LUAD tumors with OS follow-up, 35 deaths; \cite{DATA08}), \texttt{GSE30219} ($n=85$ LUAD and $n=61$ LUSC tumors with OS), and \texttt{GSE19188} ($n=156$ NSCLC tumors and healthy lung controls). Probes were collapsed to 21,755 unique HGNC gene symbols by maximum variance, and raw MAS5 intensities in \texttt{GSE31210} were $\log_2(\max(x, 1))$-transformed. Normal-lung median transcript abundance was obtained from GTEx v8 (54,592 genes). For ceRNA interaction graphs, we queried AGO-CLIP-supported lncRNA--miRNA interactions across the top lung-expressed miRNAs via the ENCORI/starBase API (2,107 unique pairs spanning 630 lncRNAs and 73 mature miRNAs; \cite{DB03}) and intersected them with human miRDB v6 miRNA--mRNA predictions (218,420 RefSeq-to-HGNC mapped pairs at score $\ge 85$; filtered to score $\ge 90$ for high-specificity triplet assembly; \cite{DB06}). For siRNA efficacy modeling, we used all \NSiRNAAssays{} continuous knockdown assays from \texttt{Hu\_2431} ($n=2{,}361$), \texttt{MixSet} ($n=472$), and \texttt{Taka} ($n=702$) \cite{SI03}. Canonical human GRCh38 cDNA sequences for prioritized hub genes and 40 highly expressed normal-lung background transcripts (55,853 nt total) were retrieved via the Ensembl REST API.

\subsection{Stage 2--3: Dual-Path Stoichiometry-Aware ceRNA Inference}
\label{sec:stage23}

For each candidate triplet $t = (l, m, g)$ expressed in subtype $c \in \{\mathrm{LUAD}, \mathrm{LUSC}\}$ (cohort-median $\mathrm{TPM}_l, \mathrm{TPM}_g > 0.1$ and $\mathrm{RPM}_m > 1.0$), Path A assigns a leg-level interaction confidence score:
\begin{align}
  S_A(t) &= \tfrac{1}{2}\min\!\left(1, \frac{\log_2(1 + \mathrm{CLIP}_{l,m})}{\log_2(21)}\right) \nonumber\\
         &\quad + \tfrac{1}{2}\,\frac{\mathrm{miRDB}(m,g)}{100},
  \label{eq:patha}
\end{align}
where $\mathrm{CLIP}_{l,m}$ is the ENCORI AGO-CLIP experiment count on leg $(l, m)$ and $\mathrm{miRDB}(m,g) \in [90, 100]$ is the miRDB prediction score on leg $(m, g)$.

For Path B, we constructed the heterogeneous bipartite/tripartite interaction graph ($3{,}069$ nodes, $6{,}848$ positive edges: $1{,}591$ lncRNA--miRNA and $5{,}257$ miRNA--mRNA edges) paired with 1:1 edge-type-matched negative samples. To prevent topological data leakage, we evaluated Path B strictly under 5-fold edge-disjoint cross-validation: within each fold, the symmetrically normalized adjacency $\tilde{A} = D^{-1/2} A_{\mathrm{train}} D^{-1/2}$ was constructed exclusively from positive training edges, multi-hop propagation matrices ($\tilde{A}^2, \tilde{A}^3$) and 64-dimensional spectral embeddings ($\mathrm{TruncatedSVD}(\tilde{A} + 0.5\tilde{A}^2)$) were computed, and a LightGBM classifier predicted out-of-fold link probabilities $\hat{p}_B(l,m)$ and $\hat{p}_B(m,g)$, yielding triplet score $S_B(t) = \sqrt{\hat{p}_B(l,m)\,\hat{p}_B(m,g)}$.

Dual-path scores were then gated by subtype-specific stoichiometric weighting:
\begin{equation}
  C^{(c)}(t) = \big(\alpha S_A(t) + (1 - \alpha) S_B(t)\big)\cdot W_{\mathrm{stoich}}^{(c)}(t),
  \label{eq:fusion}
\end{equation}
\begin{align}
  W_{\mathrm{stoich}}^{(c)}(t) &= \exp\!\left(-\lambda \left|\log_2 \frac{n_{l,m}\,\widetilde{\mathrm{TPM}}_l^{(c)} + \epsilon}{n_{g,m}\,\widetilde{\mathrm{TPM}}_g^{(c)} + \epsilon}\right|\right) \nonumber\\
  &\quad \times g\!\left(\widetilde{\mathrm{RPM}}_m^{(c)}\right) \cdot \psi\!\left(\rho_{l,m}^{(c)}, \rho_{g,m}^{(c)}\right) \nonumber\\
  &\quad \times \mathbb{I}\!\left[\rho_{l,g}^{(c)} > 0.15,\; q_{l,g}^{(c)} < 0.05\right] \cdot \phi\!\left(S_{l,g \mid m}^{(c)}\right) \cdot \rho_{l,g}^{(c)},
  \label{eq:stoich}
\end{align}
where $n_{l,m}$ and $n_{g,m}$ are MRE multiplicities, $g(\widetilde{\mathrm{RPM}}_m^{(c)}) = \exp(-\gamma(\log_2(\widetilde{\mathrm{RPM}}_m^{(c)} + 1) - \mu_m)^2)$ gates intermediate miRNA expression ($\alpha = 0.5, \lambda = 0.25, \gamma = 0.08, \epsilon = 0.1$), $\rho$ denotes Spearman rank correlation across paired tumors, $S_{l,g \mid m}^{(c)} = \rho_{l,g}^{(c)} - \rho_{l,g \mid m}^{(c)}$ is the partial-correlation sensitivity score \cite{NEW50}, $\phi(s) = \mathrm{clip}(1 + 2\max(s,0), 1, 2)$, $q_{l,g}^{(c)}$ is the Benjamini--Hochberg FDR, and $\psi$ applies a soft-penalty relaxation ($\psi=1.0$ when $\rho_{l,m}<0$ and $\rho_{g,m}<0$; $0.65$ when both $<0.15$; $0.25$ otherwise) to accommodate bulk host-gene co-transcription without discarding strongly mediated triplets.

\subsection{Stage 4--5: Leakage-Free Multi-Objective Pareto Hub Prioritization}
\label{sec:stage45}

Among the top 600 mRNAs ranked by subtype-specific stoichiometry-gated ceRNA centrality $T^{(c)}(g) = \sum_{t \ni g} C^{(c)}(t)$, we formulated a multi-objective oncogenic hub priority score:
\begin{align}
  H^{(c)}(g) &= \mathbb{I}_{\mathrm{onco}}^{(c)}(g)\cdot\Big(0.35\,\widehat{T}^{(c)}(g) \nonumber\\
             &\quad + 0.40\,\widehat{P}^{(c)}(g) + 0.25\,\widehat{S}_{\mathrm{safe}}(g)\Big),
  \label{eq:pareto}
\end{align}
where $\widehat{T}^{(c)}(g)$ is min--max normalized $\log(1 + T^{(c)}(g))$, $\widehat{P}^{(c)}(g)$ normalizes $\max(0, \log\mathrm{HR}^{(c)}(g)) \cdot \max(0, \mathrm{LFC}_{\mathrm{T/N}}^{(c)}(g))$ from univariate Cox regression and tumor-vs-normal $\log_2$ fold-change, $\widehat{S}_{\mathrm{safe}}(g)$ normalizes $-\log_2(1 + \mathrm{GTEx}_{\mathrm{normal\text{-}lung}}(g))$ to penalize normal-lung housekeeping toxicity, and $\mathbb{I}_{\mathrm{onco}}^{(c)}(g)$ gates overexpressed oncogenic targets ($\mathrm{LFC}_{\mathrm{T/N}} > 0.3$, $\mathrm{HR} > 1.0$, $\mathrm{GTEx}_{\mathrm{lung}} < 50$ TPM).

To eliminate feature-selection leakage, internal evaluation used stratified 5-fold patient-grouped cross-validation on TCGA-LUAD and TCGA-LUSC: inside every fold, differential expression, univariate Cox scores, top-15 gene selection, feature standardization, and L2-penalized Cox proportional hazards ($\lambda_2 = 1.0$) were fit exclusively on training patients and evaluated on held-out patients via Harrell's C-index. External validation applied the TCGA-trained Cox models zero-shot to completely unseen GEO cohorts (\texttt{GSE31210}, \texttt{GSE30219}, \texttt{GSE19188}).

\subsection{Stage 6--7: Locus-Grouped siRNA Modeling and Lung Off-Target Optimization}
\label{sec:stage67}

Each 19-nt antisense guide strand and its target mRNA context were encoded into 170 biophysical and sequence features: position-specific one-hot encoding ($19 \times 4 = 76$), dinucleotide (16) and trinucleotide (64) composition, nearest-neighbor RNA/RNA duplex free energy ($\Delta G_{\mathrm{all}}, \Delta G_{5'}, \Delta G_{3'}$, and 5'-to-3' thermodynamic asymmetry $\Delta\Delta G$), regional GC content (global, seed nt 2--8, cleavage core nt 9--12, 3'-tail nt 13--19), terminal base indicators (5'-A/U, 3'-G/C, pos-10 A/U), homopolymer flags, and local target mRNA GC content. Four regression learners (Ridge, Random Forest, XGBoost, LightGBM) and a weighted ensemble ($0.35\,\mathrm{XGB} + 0.35\,\mathrm{LGBM} + 0.20\,\mathrm{RF} + 0.10\,\mathrm{Ridge}$) were trained on continuous knockdown efficacy $[0, 1]$ and evaluated under three protocols: (i) random 5-fold CV, (ii) strict 15-mer locus-grouped CV (clustering any siRNAs whose 57-nt target windows share a 15-mer into connected components so no overlapping locus spans train and test folds), and (iii) zero-shot cross-dataset transfer (\texttt{Hu\_2431} $\to$ \texttt{MixSet} and \texttt{Hu\_2431} $\to$ \texttt{Taka}).

For Stage 7 therapeutic design, we tiled each prioritized hub's canonical Ensembl GRCh38 cDNA at 3-nt stride, applied biophysical viability filters ($30\% \le \mathrm{GC} \le 60\%$, no 4-nt homopolymers, no immunostimulatory \texttt{UGUGU}/\texttt{GUCCUUCAA} motifs), and scored all \NSiRNAScreened{} viable candidates via:
\begin{align}
  U_{\mathrm{siRNA}}^{(c)}(g) &= \max_{s \in \mathcal{S}(g)} \Big[\hat{E}_{\mathrm{eff}}(s) \nonumber\\
  &\quad - \beta\big(0.6\,Z_{\mathrm{seed}}^{(c)}(s) + 0.4\,A_{\mathrm{align}}^{(c)}(s)\big)\Big],
  \label{eq:sirna}
\end{align}
where $\hat{E}_{\mathrm{eff}}(s)$ is predicted knockdown potency from the combined $N = \NSiRNAAssays{}$ ensemble, $Z_{\mathrm{seed}}^{(c)}(s) \in [0, 1]$ normalizes exact 7mer-m8 and 8mer seed-complement hits across the 3'-UTRs of 40 highly expressed GTEx normal-lung transcripts, $A_{\mathrm{align}}^{(c)}(s) \in [0, 1]$ normalizes 14-mer core alignment hits across normal-lung cDNAs, and $\beta = 0.35$ balances potency against lung off-target risk.

% ============================================================================
\section{Results}
\label{sec:results}

\subsection{H1: Stoichiometry-Aware Dual-Path Fusion Improves External Replication and Biological Plausibility}
\label{sec:res_h1}

Under strict 5-fold edge-disjoint cross-validation, the Path B heterogeneous graph link predictor achieved an AUROC of \PathBAUROC{} ($\pm 0.0484$) and AUPR of \PathBAUPR{} ($\pm 0.0275$) across $3{,}069$ RNA nodes and $6{,}848$ verified interactions. Intersecting ENCORI AGO-CLIP and high-confidence miRDB edges yielded \NCandTrips{} candidate triplets, of which $137{,}616$ (LUAD) and $139{,}677$ (LUSC) met subtype expression thresholds, and \NLUADTrips{} (LUAD) and \NLUSCTrips{} (LUSC) passed stoichiometric gating ($C^{(c)}(t) > 0$).

\begin{table*}[!t]
\centering
\caption{Hypothesis H1 ablation comparing external GEO co-expression replication ($\rho > 0.15$, BH-FDR $< 0.05$) and biological stoichiometric + negative miRNA mediation plausibility across top-250 inferred ceRNA pairs.}
\label{tab:h1}
\scriptsize
\begin{tabularx}{\linewidth}{@{}lLlrrr@{}}
\toprule
\textbf{Subtype} & \textbf{ceRNA Inference Method} & \textbf{External GEO Cohort} & \textbf{Ext.\ Rep.\ (\%)} & \textbf{Ext.\ Mean $\rho$} & \textbf{Stoich.+Neg.\ miR (\%)} \\
\midrule
""" + t2_body + r"""
\bottomrule
\end{tabularx}
\end{table*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=0.88\textwidth]{figures/fig1_h1_cerna_ablation.png}
  \caption{Empirical test of Hypothesis H1 across LUAD (\texttt{GSE31210}, $n=226$) and LUSC (\texttt{GSE30219}, $n=61$). Proposed dual-path stoichiometry-aware fusion (Eqs.~\ref{eq:fusion}--\ref{eq:stoich}) doubles external GEO replication over Path A or Path B alone while raising biological stoichiometric and negative miRNA mediation plausibility nearly 3-fold above naive correlation-only selection.}
  \label{fig:h1}
\end{figure*}

Table~\ref{tab:h1} and Fig.~\ref{fig:h1} present the external GEO ablation. In LUAD (\texttt{GSE31210}, $n=226$), proposed dual-path stoichiometry-aware fusion achieved \LUADRepProp{} external replication (mean $\rho = +0.0973$), more than doubling Path A alone (\LUADRepPathA{}, $+0.0154$) and Path B alone (\LUADRepPathB{}, $+0.0207$). Crucially, while naive correlation-only selection achieved higher raw co-expression replication ($65.6\%$) due to shared-locus co-transcription, only \LUADStoichNaive{} of its top-250 pairs satisfied physiological stoichiometry and negative miRNA mediation, compared with \LUADStoichProp{} under proposed fusion (a 2.8-fold biological specificity gain). In LUSC (\texttt{GSE30219}, $n=61$), proposed fusion similarly outperformed Path A by 6.5-fold (\LUSCRepProp{} vs.\ \LUSCRepPathA{}) and Path B by 13.0-fold ($0.4\%$) while doubling stoichiometric plausibility over naive correlation (\LUSCStoichProp{} vs.\ \LUSCStoichNaive{}).

\subsection{H2: Multi-Objective Pareto Hub Prioritization Balances Prognostic Concordance and Normal-Lung Safety}
\label{sec:res_h2}

Table~\ref{tab:h2} and Fig.~\ref{fig:h2} compare four hub prioritization strategies under leakage-free patient-grouped 5-fold CV and zero-shot external GEO evaluation. In LUAD, proposed multi-objective Pareto prioritization (Eq.~\ref{eq:pareto}) achieved the highest leakage-free TCGA 5-fold CV C-index (\LUADCVProp{}) and strong zero-shot external GEO concordance (\LUADExtProp{} mean across \texttt{GSE31210} and \texttt{GSE30219-LUAD}, outperforming topological hubs at \LUADExtTopo{} by $+0.097$ and matching survival-only selection at $0.7013$). Simultaneously, Pareto prioritization halved normal-lung expression relative to survival-only selection (\LUADGTExProp{} vs.\ \LUADGTExCox{} median GTEx TPM) and reduced it 5.3-fold relative to topological hubs ($9.42$ TPM), while maintaining strong independent tumor overexpression in \texttt{GSE19188} ($+1.007$ LFC vs.\ $-0.167$ for topological hubs).

\begin{table*}[!t]
\centering
\caption{Hypothesis H2 ablation comparing leakage-free TCGA 5-fold CV C-index, zero-shot external GEO mean C-index, normal-lung safety (GTEx v8 median TPM; lower is safer), and independent \texttt{GSE19188} tumor-vs-normal log$_2$ fold-change.}
\label{tab:h2}
\scriptsize
\begin{tabularx}{\linewidth}{@{}lLrrrr@{}}
\toprule
\textbf{Subtype} & \textbf{Hub Prioritization Strategy (Top-15 Panel)} & \textbf{TCGA 5-Fold CV C} & \textbf{Ext.\ GEO Mean C} & \textbf{GTEx Lung TPM} & \textbf{GSE19188 LFC} \\
\midrule
""" + t3_body + r"""
\bottomrule
\end{tabularx}
\end{table*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=0.88\textwidth]{figures/fig2_h2_pareto_hubs.png}
  \caption{Empirical test of Hypothesis H2. Panel A compares leakage-free TCGA-LUAD 5-fold CV and external GEO C-indices. Panel B compares normal-lung median GTEx TPM across LUAD and LUSC top-15 panels, demonstrating that Eq.~(\ref{eq:pareto}) cuts normal-lung toxicity 2.0- to 2.8-fold relative to survival-only selection.}
  \label{fig:h2}
\end{figure*}

In LUSC, transcriptomic OS predictability was markedly lower across all methods (TCGA CV C-index $0.43$--$0.51$; external GEO C-index $0.50$--$0.59$), consistent with known clinical heterogeneity in squamous NSCLC. Nevertheless, Pareto prioritization still achieved the best external survival balance among oncogenic methods ($0.5281$), reduced normal-lung GTEx expression 2.8-fold relative to survival-only selection (\LUSCGTExProp{} vs.\ \LUSCGTExCox{} TPM), and flipped independent \texttt{GSE19188} tumor fold-change from $-1.073$ (survival-only) to $+0.802$.

\begin{table*}[!t]
\centering
\caption{Top-5 prioritized Pareto-optimal oncogenic ceRNA hub genes in LUAD and LUSC with dominant stoichiometry-gated axes, TCGA Cox hazard ratios, tumor-vs-normal log$_2$ fold-change, and GTEx normal-lung TPM.}
\label{tab:tophubs}
\scriptsize
\begin{tabularx}{\linewidth}{@{}llLrrrr@{}}
\toprule
\textbf{Sub.} & \textbf{Hub Gene} & \textbf{Dominant Stoichiometry-Gated ceRNA Axis} & \textbf{TCGA HR ($p$)} & \textbf{TCGA LFC} & \textbf{GTEx TPM} & \textbf{$H^{(c)}(g)$} \\
\midrule
""" + t4_body + r"""
\bottomrule
\end{tabularx}
\end{table*}

Table~\ref{tab:tophubs} lists the top-5 Pareto oncogenic ceRNA hubs per subtype. In LUAD, all five hubs exhibit strong tumor overexpression ($+1.02$ to $+1.74$ LFC) and ultra-low normal-lung expression ($0.2$--$2.7$ TPM), led by \textit{TFAP2A} ($\mathrm{HR}=1.29, p=0.0001$), \textit{CHEK1} ($\mathrm{HR}=1.34, p<0.0001$), \textit{KIF23} ($\mathrm{HR}=1.31, p=0.0001$), \textit{SALL4}, and \textit{IGF2BP3} ($\mathrm{HR}=1.28, p=0.0004$). In LUSC, distinct squamous oncogenic axes emerge, including \textit{MRPL20-AS1}/\textit{hsa-miR-15a-5p}/\textit{CCNE1} ($\mathrm{LFC}=+2.96$, GTEx $1.9$ TPM) and \textit{MEG3}/\textit{hsa-let-7g-5p}/\textit{SALL4} ($\mathrm{LFC}=+1.58$, GTEx $0.2$ TPM), alongside shared \textit{TFAP2A} ($\mathrm{LFC}=+3.44$).

\subsection{H3: Target-mRNA Leakage Audit and Joint Lung Off-Target siRNA Design}
\label{sec:res_h3}

Table~\ref{tab:h3a} and Fig.~\ref{fig:h3a} quantify target-mRNA data leakage across all \NSiRNAAssays{} experimental knockdown assays. Clustering overlapping 57-nt target windows by 15-mer connectivity revealed 484 distinct loci in \texttt{Hu\_2431}, 210 in \texttt{MixSet}, and only 3 tiled loci in \texttt{Taka}. On \texttt{Taka}, enforcing leave-one-locus-out grouped CV caused a sharp drop from random 5-fold CV (PCC $0.7632 \to 0.7182$, $\Delta\mathrm{PCC}=-0.0450$; AUROC $0.8740 \to 0.8493$), confirming that random splits inflate apparent accuracy when adjacent tiled siRNAs span train and test folds. On the larger multi-gene \texttt{Hu\_2431} benchmark, the ensemble maintained robust grouped-CV generalization (PCC $= 0.6422$, AUROC $= 0.8326$, RMSE $= 0.1150$) and transferred zero-shot to completely unseen laboratories (\texttt{Hu\_2431} $\to$ \texttt{MixSet}: PCC $= 0.5710$, AUROC $= 0.7940$; \texttt{Hu\_2431} $\to$ \texttt{Taka}: PCC $= 0.6411$, AUROC $= 0.8237$).

\begin{table*}[!t]
\centering
\caption{Hypothesis H3a: Target-mRNA leakage audit comparing Random 5-Fold CV, 15-mer Locus-Grouped CV, and Cross-Dataset Zero-Shot generalization for the biophysical siRNA efficacy ensemble.}
\label{tab:h3a}
\scriptsize
\begin{tabularx}{\linewidth}{@{}lrrLrrrr@{}}
\toprule
\textbf{Dataset} & \textbf{$N$} & \textbf{Loci} & \textbf{Evaluation Protocol} & \textbf{PCC} & \textbf{SPCC} & \textbf{AUROC} & \textbf{RMSE} \\
\midrule
""" + t5_body + r"""
\bottomrule
\end{tabularx}
\end{table*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=0.88\textwidth]{figures/fig3_h3a_sirna_leakage.png}
  \caption{Empirical test of Hypothesis H3a. Panel A quantifies target-mRNA leakage between Random 5-Fold CV and 15-mer Locus-Grouped CV across \texttt{Hu\_2431}, \texttt{MixSet}, and tiled \texttt{Taka}. Panel B compares individual learners against the ensemble on \texttt{Hu\_2431} under grouped CV.}
  \label{fig:h3a}
\end{figure*}

Screening \NSiRNAScreened{} biophysically viable 19-nt candidates across the 8 canonical Ensembl GRCh38 hub transcripts (Table~\ref{tab:h3b}; Fig.~\ref{fig:h3b}) confirmed Hypothesis H3b. Relative to efficacy-only selection ($\beta = 0$), joint Pareto optimization (Eq.~\ref{eq:sirna}, $\beta = 0.35$) reduced normal-lung 3'-UTR 7mer seed off-targets by \LUADSeedRed{} in LUAD (composite $R_{\mathrm{off}}$ reduction \LUADRoffRed{}) and \LUSCSeedRed{} in LUSC ($R_{\mathrm{off}}$ reduction \LUSCRoffRed{}), while trading off only \LUADEffDelta{} percentage points (LUAD) and \LUSCEffDelta{} percentage points (LUSC) in mean predicted knockdown efficacy. Every prioritized hub yielded a high-potency candidate duplex ($\hat{E}_{\mathrm{eff}} = 0.762$--$0.845$) with $\le 2$ normal-lung 7mer seed hits, including zero-off-target guides for \textit{KIF23} (\texttt{5'-UUCUAAUCUGCGUUUGUCA-3'}, $\hat{E}_{\mathrm{eff}} = 0.793$) and \textit{USP42} (\texttt{5'-UCUUGAAUGUCUCUUCUUU-3'}, $\hat{E}_{\mathrm{eff}} = 0.810$).

\begin{table*}[!t]
\centering
\caption{Hypothesis H3b: Top Pareto-optimal 19-nt antisense siRNA guide candidates designed for prioritized LUAD and LUSC oncogenic ceRNA hubs via Eq.~(\ref{eq:sirna}) ($\beta = 0.35$).}
\label{tab:h3b}
\scriptsize
\begin{tabularx}{\linewidth}{@{}lllLrrrr@{}}
\toprule
\textbf{Sub.} & \textbf{Hub} & \textbf{Ensembl cDNA} & \textbf{Guide Strand (5'$\to$3')} & \textbf{GC\%} & \textbf{$\hat{E}_{\mathrm{eff}}$} & \textbf{7mer Off-Tgt} & \textbf{$U_{\mathrm{siRNA}}$} \\
\midrule
""" + t6_body + r"""
\bottomrule
\end{tabularx}
\end{table*}

\begin{figure*}[!t]
  \centering
  \includegraphics[width=0.88\textwidth]{figures/fig4_h3b_offtarget_design.png}
  \caption{Empirical test of Hypothesis H3b across prioritized LUAD and LUSC oncogenic ceRNA hubs. Joint optimization via Eq.~(\ref{eq:sirna}) eliminates \LUADSeedRed{} (LUAD) and \LUSCSeedRed{} (LUSC) of normal-lung 3'-UTR 7mer seed off-targets relative to efficacy-only selection while preserving $>0.76$ predicted knockdown potency.}
  \label{fig:h3b}
\end{figure*}

\FloatBarrier

% ============================================================================
\section{Discussion}
\label{sec:discussion}

This study demonstrates that bridging ceRNA network inference, prognostic hub prioritization, and therapeutic siRNA design in lung cancer is both computationally tractable and empirically advantageous when governed by strict anti-leakage and biophysical constraints. Three findings warrant particular attention.

First, our H1 ablation resolves a recurring paradox in clinical ceRNA bioinformatics: correlation-only methods exhibit high external co-expression replication ($65.6\%$ in LUAD) precisely because they enrich for co-transcribed or chromosomally linked gene pairs rather than miRNA-titrated competitors. Imposing quantitative stoichiometry and negative miRNA mediation (Eq.~\ref{eq:stoich}) filters out these co-transcription artifacts, raising biological plausibility nearly 3-fold (\LUADStoichProp{} vs.\ \LUADStoichNaive{}) while still doubling external GEO replication over database-only or graph-only inference.

Second, our subtype-stratified H2 analysis highlights a sharp biological asymmetry between LUAD and LUSC. In LUAD, Pareto hub prioritization delivered strong leakage-free internal (\LUADCVProp{}) and external (\LUADExtProp{}) survival discrimination while uncovering clinically coherent cell-cycle and embryonic-reprogramming drivers (\textit{CHEK1}, \textit{KIF23}, \textit{TFAP2A}, \textit{IGF2BP3}, \textit{SALL4}) with minimal normal-lung expression ($0.2$--$2.7$ TPM). In LUSC, bulk transcriptomic OS concordance remained modest across all strategies, underscoring the need to integrate somatic copy-number alterations and tumor-microenvironment features alongside RNA expression for squamous lung cancer.

Third, our H3 experiments confirm that locus-grouped evaluation is mandatory on tiled siRNA benchmarks such as \texttt{Taka}, and that explicitly penalizing normal-lung 3'-UTR 7mer/8mer seed complementarity cuts off-target burden by more than half at negligible potency cost. Key limitations of this computational study include reliance on bulk poly-A TCGA RNA-seq (which depletes circular RNAs, necessitating future Ribo-Zero cohorts), a 40-transcript normal-lung background panel for rapid seed indexing (expandable to the complete expressed lung 3'-UTRome), and the absence of wet-lab RT-qPCR knockdown and lipid-nanoparticle cytotoxicity assays. Experimental validation of the top LUAD (\textit{CHEK1}, \textit{KIF23}, \textit{TFAP2A}) and LUSC (\textit{CCNE1}, \textit{SALL4}) 2'-OMe/2'-F-modified siRNA duplexes in A549 (LUAD) and H520 (LUSC) cell lines is the immediate next step.

% ============================================================================
\section{Conclusion}
\label{sec:conclusion}

We developed and empirically validated an end-to-end, leakage-free seven-stage computational framework connecting subtype-specific lung cancer ceRNA stoichiometry to Pareto hub prioritization and off-target-aware siRNA design. Across full NCI GDC TCGA-LUAD and TCGA-LUSC cohorts, three independent GEO clinical cohorts, GTEx v8 normal lung, AGO-CLIP/miRDB graphs, and \NSiRNAAssays{} experimental siRNA assays, all three hypotheses (H1--H3) were empirically substantiated. The resulting candidate 19-nt antisense duplexes targeting low-toxicity oncogenic hubs (\textit{TFAP2A}, \textit{CHEK1}, \textit{KIF23}, \textit{SALL4}, \textit{IGF2BP3}, and \textit{CCNE1}) provide a reproducible, biophysically grounded shortlist for wet-lab RNAi translation in NSCLC.

\vspace{6pt}
\noindent\colorbox{oupbg}{%
  \parbox{\dimexpr\linewidth-2\fboxsep\relax}{%
    \vspace{4pt}
    {\sffamily\small\bfseries\color{oupnavy}Key Points}\\[2pt]
    \begin{itemize}
      \setlength{\itemsep}{2pt}\setlength{\parskip}{0pt}\setlength{\leftmargin}{12pt}
      \footnotesize
      \item Stoichiometry-aware dual-path ceRNA fusion doubles external GEO replication over Path A or Path B alone and raises biological plausibility to \LUADStoichProp{} in LUAD.
      \item Leakage-free Pareto hub prioritization achieves \LUADCVProp{} TCGA-LUAD CV and \LUADExtProp{} external GEO C-indices while halving normal-lung GTEx expression.
      \item Locus-grouped CV exposes a $-0.0450$ PCC leakage inflation on tiled siRNA benchmarks (\texttt{Taka}) relative to random splits.
      \item Joint efficacy-specificity optimization across \NSiRNAScreened{} Ensembl candidates cuts normal-lung 7mer seed off-targets by \LUADSeedRed{} (LUAD) and \LUSCSeedRed{} (LUSC).
    \end{itemize}
    \vspace{2pt}
  }%
}
\vspace{4pt}

\section*{Author contributions}
\textbf{S.M.:} Conceptualization, Methodology, Software, Data Curation, Formal Analysis, Writing -- Original Draft. \textbf{A.K.G.:} Methodology, Validation, Writing -- Review \& Editing. \textbf{S.A.:} Supervision, Biological Validation, Writing -- Review \& Editing.

\section*{Conflict of interest}
None declared.

\section*{Funding}
This research received no specific grant from any funding agency in the public, commercial, or not-for-profit sectors.

\section*{Data availability}
All primary datasets are publicly available via NCI GDC (TCGA-LUAD, TCGA-LUSC), NCBI GEO (\texttt{GSE31210}, \texttt{GSE30219}, \texttt{GSE19188}), GTEx Portal v8, ENCORI/starBase, miRDB v6, Ensembl GRCh38, and OligoFormer (\texttt{Hu\_2431}, \texttt{MixSet}, \texttt{Taka}). Complete analysis scripts, processed result tables, and LaTeX source files are archived in the companion project repository.

\section*{Biographical notes}
\textbf{Swagotam Malakar} is a computer science researcher at United International University, Dhaka, focusing on graph representation learning, multi-omics cancer bioinformatics, and computational RNAi design. \textbf{Abhijit Kumar Ghosh} is a faculty member at European University of Bangladesh and an alumnus of BRAC University, Dhaka, specializing in computational biology and translational oncology. \textbf{Sanzed Alam} is a faculty member in Biotechnology and Genetic Engineering at United International University, Dhaka, focusing on cancer genomics and molecular therapeutics.

{\raggedright
\bibliographystyle{unsrtnat}
\bibliography{slr_references_audited}
}

\end{document}
"""

out_tex = MS / "Main_Paper_Lung_ceRNA_Pareto_siRNA.tex"
out_tex.write_text(tex, encoding="utf-8")
print(f"Wrote {out_tex} ({len(tex):,} chars, {len(tex.splitlines())} lines)")
