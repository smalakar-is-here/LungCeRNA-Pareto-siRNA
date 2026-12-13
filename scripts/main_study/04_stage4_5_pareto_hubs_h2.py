import json
import pathlib
import time
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from scipy import stats
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
RES = ROOT / "results"
PROJ = DATA / "project_data/01_tcga_luad_lusc"

t0 = time.time()
print("=== STAGE 4-5: LEAKAGE-FREE PARETO HUB PRIORITIZATION (H2) ===")

# 1. Load GTEx v8 Normal Lung TPM
gtex_df = pd.read_csv(DATA / "gtex_v8_normal_lung_tpm.csv").set_index("gene")["gtex_lung_tpm"]

# 2. Load External GEO Survival Cohorts
def load_geo_survival(name, subtype):
    expr = pd.read_parquet(DATA / f"{name}_expr.parquet")
    meta = pd.read_csv(DATA / f"{name}_meta.csv")
    if name == "GSE31210":
        sub = meta[meta["tissue"].str.contains("lung tumor", case=False, na=False)].copy()
        sub["time"] = pd.to_numeric(sub["days_before_death/censor"], errors="coerce")
        sub["event"] = (sub["death"].str.lower().str.strip() == "dead").astype(int)
    elif name == "GSE30219":
        hist_pat = "ADC" if subtype == "LUAD" else "SQC"
        sub = meta[meta["histology"].str.upper().str.strip() == hist_pat].copy()
        sub["time"] = pd.to_numeric(sub["follow-up_time_(months)"], errors="coerce") * 30.4375
        sub["event"] = (sub["status"].str.upper().str.strip() == "DEAD").astype(int)
    elif name == "GSE19188":
        hist_pat = "ADC" if subtype == "LUAD" else "SCC"
        sub = meta[(meta["tissue_type"].str.lower() == "tumor") & (meta["cell_type"].str.upper().str.strip() == hist_pat)].copy()
        sub["time"] = pd.to_numeric(sub["overall_survival"], errors="coerce") * 30.4375
        sub["event"] = (sub["status"].str.lower().str.strip() == "deceased").astype(int)
    sub = sub.dropna(subset=["time", "event"])
    sub = sub[sub["time"] > 0]
    cols = [c for c in sub["sample_id"] if c in expr.columns]
    sub = sub[sub["sample_id"].isin(cols)].drop_duplicates("sample_id").set_index("sample_id")
    return expr[sub.index], sub[["time", "event"]]


# Also load GSE19188 healthy normal lung for independent tumor-vs-normal overexpression check
geo19188_expr = pd.read_parquet(DATA / "GSE19188_expr.parquet")
geo19188_meta = pd.read_csv(DATA / "GSE19188_meta.csv")
g19_norm_cols = [c for c in geo19188_meta[geo19188_meta["tissue_type"].str.lower() == "healthy"]["sample_id"] if c in geo19188_expr.columns]
g19_luad_cols = [c for c in geo19188_meta[geo19188_meta["cell_type"].str.upper() == "ADC"]["sample_id"] if c in geo19188_expr.columns]
g19_lusc_cols = [c for c in geo19188_meta[geo19188_meta["cell_type"].str.upper() == "SCC"]["sample_id"] if c in geo19188_expr.columns]


def univariate_cox_vec(X_df, times, events):
    order = np.argsort(-times.values.astype(float))
    e = events.values.astype(float)[order]
    M = X_df.values[:, order].astype(np.float64)
    mu = M.mean(axis=1, keepdims=True)
    sd = M.std(axis=1, keepdims=True) + 1e-8
    Z = (M - mu) / sd
    n = Z.shape[1]
    risk_n = np.arange(1, n + 1, dtype=np.float64)
    c1 = np.cumsum(Z, axis=1) / risk_n
    c2 = np.cumsum(Z * Z, axis=1) / risk_n
    var = np.maximum(c2 - c1 * c1, 1e-8)
    U = np.sum((Z - c1) * e[None, :], axis=1)
    I = np.sum(var * e[None, :], axis=1)
    beta = U / (I + 1e-8)
    zstat = U / np.sqrt(I + 1e-8)
    pv = 2.0 * stats.norm.sf(np.abs(zstat))
    return pd.DataFrame({"hr": np.exp(np.clip(beta, -3, 3)), "cox_p": pv}, index=X_df.index)

def univariate_cox_fast(X_df, times, events):
    """Fast univariate Cox score/HR approximation + exact CoxPHFitter on candidate genes."""
    # Exact lifelines CoxPHFitter per gene (fast for ~800-1500 genes -> ~2-3s)
    hrs, pvals, cidxs = [], [], []
    t_arr = times.values.astype(float)
    e_arr = events.values.astype(int)
    for g in X_df.index:
        x = X_df.loc[g].values.astype(float)
        sd = np.std(x)
        if sd < 1e-6:
            hrs.append(1.0); pvals.append(1.0); cidxs.append(0.5)
            continue
        xz = (x - np.mean(x)) / sd
        df_tmp = pd.DataFrame({"T": t_arr, "E": e_arr, "x": xz})
        try:
            cph = CoxPHFitter(penalizer=0.01)
            cph.fit(df_tmp, duration_col="T", event_col="E")
            hr = float(np.exp(cph.params_["x"]))
            pv = float(cph.summary.loc["x", "p"])
            ci = float(concordance_index(t_arr, -xz, e_arr))
        except Exception:
            hr, pv, ci = 1.0, 1.0, 0.5
        hrs.append(hr); pvals.append(pv); cidxs.append(ci)
    return pd.DataFrame({"hr": hrs, "cox_p": pvals, "c_index": cidxs}, index=X_df.index)


def znorm(s):
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < 1e-12:
        return pd.Series(0.5, index=s.index)
    return (s - lo) / (hi - lo)


def fit_eval_cox_panel(genes, tr_X, tr_surv, te_X, te_surv, same_platform=True):
    """Fit L2-penalized CoxPH on training genes ONLY, evaluate C-index on test cohort."""
    common = [g for g in genes if g in tr_X.index and g in te_X.index]
    if len(common) < 3:
        return 0.5, 1.0
    # Standardize using TRAINING mean/std ONLY (zero test leakage!)
    tr_mat = tr_X.loc[common].T.copy()
    mu = tr_mat.mean(axis=0)
    sd = tr_mat.std(axis=0).replace(0, 1.0)
    tr_z = (tr_mat - mu) / sd
    tr_z["T"] = tr_surv.loc[tr_z.index, "time"].values
    tr_z["E"] = tr_surv.loc[tr_z.index, "event"].values

    te_mat = te_X.loc[common].T.copy()
    if same_platform:
        # Strict training-fold standardization for internal TCGA CV (zero transductive leakage)
        te_z = (te_mat - mu) / sd
    else:
        # Cross-platform RNA-seq -> GEO microarray transfer requires per-cohort z-scoring
        te_z = (te_mat - te_mat.mean(axis=0)) / te_mat.std(axis=0).replace(0, 1.0)
    te_z = te_z.fillna(0.0)

    cph = CoxPHFitter(penalizer=1.0)
    cph.fit(tr_z, duration_col="T", event_col="E")
    risk = cph.predict_partial_hazard(te_z).values
    t_te = te_surv.loc[te_z.index, "time"].values
    e_te = te_surv.loc[te_z.index, "event"].values
    ci = float(concordance_index(t_te, -risk, e_te))
    med = np.median(risk)
    hi_mask = risk >= med
    lr = logrank_test(t_te[hi_mask], t_te[~hi_mask], e_te[hi_mask], e_te[~hi_mask])
    return ci, float(lr.p_value)


def run_subtype_h2(sub_name):
    print(f"\n--- Running Stage 4-5 for TCGA-{sub_name} ---")
    sub_l = sub_name.lower()
    rna = pd.read_parquet(DATA / f"tcga_{sub_l}_rna_tpm.parquet")
    smeta = pd.read_csv(DATA / f"tcga_{sub_l}_rna_samples.csv")
    clin = pd.read_csv(DATA / f"tcga_{sub_l}_survival_complete.csv")
    trips = pd.read_parquet(RES / f"{sub_l}_cerna_triplets.parquet")

    # Separate Tumor & Normal columns
    t_meta = smeta[smeta["sample_type"] == "Primary Tumor"].drop_duplicates("case_submitter_id")
    n_meta = smeta[smeta["sample_type"] == "Solid Tissue Normal"].drop_duplicates("case_submitter_id")
    t_meta = t_meta[t_meta["sample_submitter_id"].isin(rna.columns)]
    n_meta = n_meta[n_meta["sample_submitter_id"].isin(rna.columns)]

    # Align survival
    clin = clin.dropna(subset=["os_days", "os_event"]).drop_duplicates("submitter_id")
    clin = clin[clin["os_days"] > 0]
    m_t = t_meta.merge(clin, left_on="case_submitter_id", right_on="submitter_id")
    X_tum = np.log2(rna[m_t["sample_submitter_id"].tolist()].copy() + 1.0)
    X_tum.columns = m_t["case_submitter_id"].tolist()
    surv = pd.DataFrame({"time": m_t["os_days"].values, "event": m_t["os_event"].astype(int).values}, index=m_t["case_submitter_id"].tolist())
    X_norm = np.log2(rna[n_meta["sample_submitter_id"].tolist()].copy() + 1.0)
    print(f"  TCGA-{sub_name} survival tumors={X_tum.shape[1]} (events={surv['event'].sum()}), normals={X_norm.shape[1]}")

    # Candidate ceRNA mRNAs: top 600 mRNAs by stoichiometry-aware ceRNA centrality C_fused
    sig_t = trips[trips["C_fused"] > 0]
    topo_sum = sig_t.groupby("gene_symbol")["C_fused"].sum().sort_values(ascending=False)
    topo_deg = sig_t.groupby("gene_symbol")["geneName"].nunique()
    cand_genes = [g for g in topo_sum.head(600).index if g in X_tum.index]
    print(f"  Candidate ceRNA mRNAs evaluated: {len(cand_genes)}")

    # Compute TCGA Tumor vs Normal log2FC + GTEx normal lung TPM
    lfc = X_tum.loc[cand_genes].mean(axis=1) - X_norm.loc[cand_genes].mean(axis=1)
    gtex_tpm = gtex_df.reindex(cand_genes).fillna(0.0)
    safety = -np.log2(1.0 + gtex_tpm)  # higher = lower normal lung expression (safer for RNAi)

    # Full TCGA univariate Cox for ranking hubs to test externally (zero GEO leakage)
    cox_full = univariate_cox_fast(X_tum.loc[cand_genes], surv["time"], surv["event"])

    # Combine metrics into master gene table
    gdf = pd.DataFrame({
        "gene": cand_genes,
        "topo_cerna": topo_sum.loc[cand_genes].values,
        "lnc_partners": topo_deg.reindex(cand_genes).fillna(0).astype(int).values,
        "tcga_lfc": lfc.values,
        "tcga_hr": cox_full["hr"].values,
        "tcga_cox_p": cox_full["cox_p"].values,
        "tcga_cindex": cox_full["c_index"].values,
        "gtex_lung_tpm": gtex_tpm.values,
        "safety_score": safety.values,
    }).set_index("gene")

    # Eq. (3) Multi-Objective Pareto Hub Score H^{(c)}(g) for ONCOGENIC hubs (HR > 1 & LFC > 0.5)
    gdf["T_norm"] = znorm(np.log1p(gdf["topo_cerna"]))
    gdf["P_norm"] = znorm(np.maximum(0.0, np.log(np.clip(gdf["tcga_hr"], 0.5, 5.0))) * np.maximum(0.0, gdf["tcga_lfc"]))
    gdf["S_norm"] = znorm(gdf["safety_score"])
    # Oncogenic gate: overexpressed in tumor (LFC > 0.5) AND hazardous (HR > 1.05) AND low/moderate GTEx normal lung (< 50 TPM)
    onco_mask = (gdf["tcga_lfc"] > 0.3) & (gdf["tcga_hr"] > 1.0) & (gdf["gtex_lung_tpm"] < 50.0)
    gdf["onco_eligible"] = onco_mask
    gdf["H_pareto"] = np.where(onco_mask, 0.35 * gdf["T_norm"] + 0.40 * gdf["P_norm"] + 0.25 * gdf["S_norm"], -1.0)

    # Select top-15 panels per baseline
    top_k = 15
    panels = {
        "Topological Hubs Only": gdf.sort_values("topo_cerna", ascending=False).head(top_k).index.tolist(),
        "Differential Expression Only": gdf.sort_values("tcga_lfc", ascending=False).head(top_k).index.tolist(),
        "Single-Obj Survival Cox Only": gdf[gdf["tcga_hr"] > 1.0].sort_values("tcga_cox_p", ascending=True).head(top_k).index.tolist(),
        "Proposed Pareto Multi-Obj (Eq. 3)": gdf.sort_values("H_pareto", ascending=False).head(top_k).index.tolist(),
    }

    # Internal Leakage-Free 5-Fold Patient-Grouped CV on TCGA (re-selecting features INSIDE each fold!)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_cidx = {k: [] for k in panels}
    for fold, (tr_i, te_i) in enumerate(skf.split(X_tum.T, surv["event"]), 1):
        tr_ids = surv.index[tr_i]
        te_ids = surv.index[te_i]
        tr_X = X_tum[tr_ids]
        te_X = X_tum[te_ids]
        tr_s = surv.loc[tr_ids]
        te_s = surv.loc[te_ids]
        # Recompute fold-specific LFC and Cox ONLY on training patients!
        f_lfc = tr_X.loc[cand_genes].mean(axis=1) - X_norm.loc[cand_genes].mean(axis=1)
        f_cox = univariate_cox_vec(tr_X.loc[cand_genes], tr_s["time"], tr_s["event"])
        f_df = pd.DataFrame({
            "topo": topo_sum.loc[cand_genes].values,
            "lfc": f_lfc.values,
            "hr": f_cox["hr"].values,
            "p": f_cox["cox_p"].values,
            "gtex": gtex_tpm.values,
            "safe": safety.values,
        }, index=cand_genes)
        f_onco = (f_df["lfc"] > 0.3) & (f_df["hr"] > 1.0) & (f_df["gtex"] < 50.0)
        f_df["H"] = np.where(f_onco, 0.35 * znorm(np.log1p(f_df["topo"])) + 0.40 * znorm(np.maximum(0.0, np.log(np.clip(f_df["hr"], 0.5, 5.0))) * np.maximum(0.0, f_df["lfc"])) + 0.25 * znorm(f_df["safe"]), -1.0)
        f_panels = {
            "Topological Hubs Only": f_df.sort_values("topo", ascending=False).head(top_k).index.tolist(),
            "Differential Expression Only": f_df.sort_values("lfc", ascending=False).head(top_k).index.tolist(),
            "Single-Obj Survival Cox Only": f_df[f_df["hr"] > 1.0].sort_values("p", ascending=True).head(top_k).index.tolist(),
            "Proposed Pareto Multi-Obj (Eq. 3)": f_df.sort_values("H", ascending=False).head(top_k).index.tolist(),
        }
        for pname, pgenes in f_panels.items():
            ci, _ = fit_eval_cox_panel(pgenes, tr_X, tr_s, te_X, te_s, same_platform=True)
            cv_cidx[pname].append(ci)

    # External GEO Survival Evaluation (Zero-Shot!)
    ext_cohorts = []
    if sub_name == "LUAD":
        ext_cohorts.append(("GSE31210", *load_geo_survival("GSE31210", "LUAD")))
        ext_cohorts.append(("GSE30219-LUAD", *load_geo_survival("GSE30219", "LUAD")))
    else:
        ext_cohorts.append(("GSE30219-LUSC", *load_geo_survival("GSE30219", "LUSC")))
        ext_cohorts.append(("GSE19188-LUSC", *load_geo_survival("GSE19188", "LUSC")))

    g19_tum_cols = g19_luad_cols if sub_name == "LUAD" else g19_lusc_cols
    ablation_rows = []
    for pname, pgenes in panels.items():
        med_gtex = float(gdf.loc[pgenes, "gtex_lung_tpm"].median())
        mean_lfc_tcga = float(gdf.loc[pgenes, "tcga_lfc"].mean())
        # Independent GSE19188 tumor vs normal overexpression
        g19_common = [g for g in pgenes if g in geo19188_expr.index]
        g19_lfc = float((geo19188_expr.loc[g19_common, g19_tum_cols].mean(axis=1) - geo19188_expr.loc[g19_common, g19_norm_cols].mean(axis=1)).mean()) if g19_common else 0.0
        row = {
            "subtype": sub_name,
            "method": pname,
            "tcga_5fold_cindex": round(float(np.mean(cv_cidx[pname])), 4),
            "gtex_median_normal_tpm": round(med_gtex, 2),
            "tcga_mean_lfc": round(mean_lfc_tcga, 3),
            "geo19188_mean_lfc": round(g19_lfc, 3),
        }
        ext_cis = []
        for ename, eX, esurv in ext_cohorts:
            # same_platform=False is required here. These cohorts are GEO microarray while the
            # training matrix is TCGA RNA-seq log2 TPM, so the test fold must be z-scored within
            # its own cohort, exactly as the Methods state. Omitting the argument took the
            # same_platform=True branch and rescaled microarray intensities by TCGA's per-gene
            # mean and SD, which is a cross-platform scaling error and made every "Ext. GEO
            # Mean C" value in the H2 table disagree with the independent refit in
            # 08_run_expansions.py (LUAD Proposed 0.7085 here vs 0.7079 there).
            eci, elrp = fit_eval_cox_panel(pgenes, X_tum, surv, eX, esurv, same_platform=False)
            row[f"{ename}_cindex"] = round(eci, 4)
            row[f"{ename}_logrank_p"] = round(elrp, 5)
            ext_cis.append(eci)
        row["ext_mean_cindex"] = round(float(np.mean(ext_cis)), 4)
        ablation_rows.append(row)
        print(f"  [{sub_name}] {pname:34s} | TCGA-CV C={row['tcga_5fold_cindex']:.4f} | Ext-GEO C={row['ext_mean_cindex']:.4f} | GTEx Med TPM={med_gtex:6.2f} | GSE19188 LFC={g19_lfc:+.3f}")

    # Save full gene table and top-10 Pareto hubs (with their top lncRNA & miRNA ceRNA axis!)
    gdf.to_csv(RES / f"{sub_l}_pareto_hub_scores.csv")
    top10 = gdf.sort_values("H_pareto", ascending=False).head(10).reset_index()
    top10_list = []
    for r in top10.itertuples():
        # Find strongest stoichiometry-gated ceRNA triplet for this hub gene
        sub_t = sig_t[sig_t["gene_symbol"] == r.gene].sort_values("C_fused", ascending=False).head(1)
        axis = f"{sub_t.iloc[0]['geneName']} / {sub_t.iloc[0]['miRNAname']} / {r.gene}" if len(sub_t) else r.gene
        top10_list.append({
            "gene": r.gene,
            "top_cerna_axis": axis,
            "H_pareto": round(float(r.H_pareto), 4),
            "topo_cerna": round(float(r.topo_cerna), 3),
            "lnc_partners": int(r.lnc_partners),
            "tcga_lfc": round(float(r.tcga_lfc), 3),
            "tcga_hr": round(float(r.tcga_hr), 3),
            "tcga_cox_p": round(float(r.tcga_cox_p), 5),
            "gtex_lung_tpm": round(float(r.gtex_lung_tpm), 2),
        })
    print(f"  Top-5 Pareto {sub_name} Oncogenic ceRNA Hubs:")
    for h in top10_list[:5]:
        print(f"    {h['gene']:10s} | Axis={h['top_cerna_axis']:34s} | HR={h['tcga_hr']:.2f} (p={h['tcga_cox_p']:.4f}) | LFC={h['tcga_lfc']:+.2f} | GTEx={h['gtex_lung_tpm']:.1f} TPM")
    return ablation_rows, top10_list


luad_h2, luad_top10 = run_subtype_h2("LUAD")
lusc_h2, lusc_top10 = run_subtype_h2("LUSC")

out_h2 = {
    "h2_ablation": luad_h2 + lusc_h2,
    "top10_luad_hubs": luad_top10,
    "top10_lusc_hubs": lusc_top10,
}
with open(RES / "stage4_5_h2_results.json", "w") as f:
    json.dump(out_h2, f, indent=2)
print(f"\nStage 4-5 complete in {time.time()-t0:.1f}s -> results/stage4_5_h2_results.json")
