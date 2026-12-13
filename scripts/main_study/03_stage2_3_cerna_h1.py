import json
import pathlib
import time

import networkx as nx
import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold
from statsmodels.stats.multitest import multipletests
from xgboost import XGBClassifier

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

t0 = time.time()
print("=== STAGE 2-3: DUAL-PATH STOICHIOMETRY-AWARE ceRNA INFERENCE (H1) ===")

# 1. Load ENCORI + miRDB + TCGA-LUAD + TCGA-LUSC + External GEO
encori = pd.read_parquet(DATA / "encori_lncrna_mirna_mapped.parquet")
mirdb = pd.read_parquet(DATA / "mirdb_v6_mapped.parquet")

luad_rna = pd.read_parquet(DATA / "tcga_luad_rna_tpm.parquet")
lusc_rna = pd.read_parquet(DATA / "tcga_lusc_rna_tpm.parquet")
luad_mir = pd.read_parquet(DATA / "tcga_luad_mirna_rpm.parquet")
lusc_mir = pd.read_parquet(DATA / "tcga_lusc_mirna_rpm.parquet")

luad_rna_s = pd.read_csv(DATA / "tcga_luad_rna_samples.csv")
lusc_rna_s = pd.read_csv(DATA / "tcga_lusc_rna_samples.csv")
luad_mir_s = pd.read_csv(DATA / "tcga_luad_mirna_samples.csv")
lusc_mir_s = pd.read_csv(DATA / "tcga_lusc_mirna_samples.csv")

# Helper to align paired tumor RNA & miRNA samples by case_submitter_id
def align_paired_tumors(rna_df, mir_df, rna_meta, mir_meta):
    rt = rna_meta[rna_meta["sample_type"] == "Primary Tumor"].drop_duplicates("case_submitter_id")
    mt = mir_meta[mir_meta["sample_type"] == "Primary Tumor"].drop_duplicates("case_submitter_id")
    rt = rt[rt["sample_submitter_id"].isin(rna_df.columns)]
    mt = mt[mt["sample_submitter_id"].isin(mir_df.columns)]
    m = rt.merge(mt, on="case_submitter_id", suffixes=("_rna", "_mir"))
    r_mat = rna_df[m["sample_submitter_id_rna"].tolist()].copy()
    r_mat.columns = m["case_submitter_id"].tolist()
    m_mat = mir_df[m["sample_submitter_id_mir"].tolist()].copy()
    m_mat.columns = m["case_submitter_id"].tolist()
    return r_mat, m_mat

luad_r, luad_m = align_paired_tumors(luad_rna, luad_mir, luad_rna_s, luad_mir_s)
lusc_r, lusc_m = align_paired_tumors(lusc_rna, lusc_mir, lusc_rna_s, lusc_mir_s)
print(f"Paired primary tumors: LUAD={luad_r.shape[1]}, LUSC={lusc_r.shape[1]}")

# 2. Build candidate Path A triplets (l, m, g) expressed in LUAD or LUSC
luad_genes = set(luad_r.index[luad_r.median(axis=1) > 0.2])
lusc_genes = set(lusc_r.index[lusc_r.median(axis=1) > 0.2])
expr_genes = luad_genes | lusc_genes

luad_mirs = set(luad_m.index[luad_m.median(axis=1) > 1.0])
lusc_mirs = set(lusc_m.index[lusc_m.median(axis=1) > 1.0])
expr_mirs = luad_mirs | lusc_mirs

enc_f = encori[encori["geneName"].isin(expr_genes) & encori["mirna_precursor"].isin(expr_mirs)].copy()
# Filter miRDB to high-confidence score >= 90 to keep candidate pool focused on high-specificity MREs
mdb_f = mirdb[(mirdb["mirdb_score"] >= 90.0) & mirdb["gene_symbol"].isin(expr_genes) & mirdb["mirna_precursor"].isin(expr_mirs)].copy()

# Normalize Path A leg scores
enc_f["s_lm"] = np.minimum(1.0, np.log2(1.0 + enc_f["clip_exp_num"]) / np.log2(21.0))
mdb_f["s_mg"] = mdb_f["mirdb_score"] / 100.0

print(f"Filtered Path A edges: lncRNA-miRNA={len(enc_f):,} ({enc_f['geneName'].nunique()} lncRNAs), miRNA-mRNA={len(mdb_f):,} ({mdb_f['gene_symbol'].nunique()} mRNAs)")

# 3. Path B: 5-Fold Edge-Disjoint Heterogeneous Graph Link Predictor (SVD + Topological Features + LightGBM)
print("Training Path B 5-fold edge-disjoint heterogeneous graph link predictor...")
# Build unified edge list of (node_u, node_v, edge_type) where node names are prefixed by type
pos_lm = [(f"L:{r.geneName}", f"M:{r.miRNAname}", 0) for r in enc_f.itertuples()]
# For tractable 5-fold graph training, restrict mRNA edges to miRNAs present in enc_f
shared_mirs = set(enc_f["miRNAname"])
mdb_s = mdb_f[mdb_f["mirna_id"].isin(shared_mirs)].copy()
pos_mg = [(f"M:{r.mirna_id}", f"G:{r.gene_symbol}", 1) for r in mdb_s.itertuples()]
all_pos = pos_lm + pos_mg
nodes = sorted(set([u for u, v, _ in all_pos] + [v for u, v, _ in all_pos]))
node2idx = {n: i for i, n in enumerate(nodes)}
N_nodes = len(nodes)
print(f"Heterogeneous graph: {N_nodes:,} nodes, {len(all_pos):,} positive edges ({len(pos_lm)} L-M, {len(pos_mg)} M-G)")

rng = np.random.default_rng(42)
pos_set = set((u, v) for u, v, _ in all_pos)
l_nodes = [n for n in nodes if n.startswith("L:")]
m_nodes = [n for n in nodes if n.startswith("M:")]
g_nodes = [n for n in nodes if n.startswith("G:")]

# Sample matched negative edges (1:1 ratio per edge type)
neg_edges = []
while len(neg_edges) < len(pos_lm):
    u = l_nodes[rng.integers(len(l_nodes))]
    v = m_nodes[rng.integers(len(m_nodes))]
    if (u, v) not in pos_set:
        neg_edges.append((u, v, 0))
while len(neg_edges) < len(pos_lm) + len(pos_mg):
    u = m_nodes[rng.integers(len(m_nodes))]
    v = g_nodes[rng.integers(len(g_nodes))]
    if (u, v) not in pos_set:
        neg_edges.append((u, v, 1))

all_edges = [(u, v, et, 1) for u, v, et in all_pos] + [(u, v, et, 0) for u, v, et in neg_edges]
edges_arr = np.array(all_edges, dtype=object)

kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds = np.zeros(len(all_edges), dtype=np.float64)
y_all = np.array([x[3] for x in all_edges], dtype=int)
fold_aucs, fold_auprs = [], []

for fold, (tr_idx, te_idx) in enumerate(kf.split(edges_arr), 1):
    # Build adjacency strictly from positive TRAINING edges (zero test edge leakage!)
    tr_pos = [all_edges[i] for i in tr_idx if all_edges[i][3] == 1]
    rows_i, cols_i = [], []
    deg = np.zeros(N_nodes, dtype=np.float32)
    for u, v, _, _ in tr_pos:
        ui, vi = node2idx[u], node2idx[v]
        rows_i.extend([ui, vi])
        cols_i.extend([vi, ui])
        deg[ui] += 1
        deg[vi] += 1
    adj = csr_matrix((np.ones(len(rows_i), dtype=np.float32), (rows_i, cols_i)), shape=(N_nodes, N_nodes))
    # Symmetric normalized adjacency D^-1/2 A D^-1/2 (training edges only)
    inv_sqrt = np.zeros_like(deg)
    nz = deg > 0
    inv_sqrt[nz] = 1.0 / np.sqrt(deg[nz])
    adj_norm = adj.multiply(inv_sqrt[:, None]).multiply(inv_sqrt[None, :]).tocsr()
    # Multi-hop propagation: A_2 = A_norm^2 (same-type similarity) & A_3 = A_norm^3 (bipartite 3-hop paths!)
    adj2 = (adj_norm @ adj_norm).tocsr()
    adj3 = (adj2 @ adj_norm).tocsr()
    svd = TruncatedSVD(n_components=64, random_state=42 + fold)
    emb = svd.fit_transform(adj_norm + 0.5 * adj2)
    def featurize(indices):
        feats = np.zeros((len(indices), 11), dtype=np.float32)
        for j, idx in enumerate(indices):
            u, v, et, _ = all_edges[idx]
            ui, vi = node2idx[u], node2idx[v]
            eu, ev = emb[ui], emb[vi]
            dot = float(np.dot(eu, ev))
            nu, nv = float(np.linalg.norm(eu) + 1e-8), float(np.linalg.norm(ev) + 1e-8)
            cos = dot / (nu * nv)
            l1 = float(np.mean(np.abs(eu - ev)))
            l2 = float(np.linalg.norm(eu - ev))
            du, dv = deg[ui], deg[vi]
            p3 = float(adj3[ui, vi])
            # Max 2-hop similarity to neighbors of v
            feats[j] = [dot, cos, l1, l2, p3, np.log1p(du), np.log1p(dv), np.log1p(du * dv), du / (dv + 1.0), np.abs(du - dv), float(et)]
        return feats

    X_tr = featurize(tr_idx)
    y_tr = y_all[tr_idx]
    X_te = featurize(te_idx)
    y_te = y_all[te_idx]

    # Path B production learner: XGBoost.
    #
    # This was LightGBM (n_estimators=150, learning_rate=0.05, num_leaves=31). The five-model
    # pairwise benchmark in 08_run_expansions.py ranks that configuration LAST of five on the
    # same edge-disjoint CV and on the identical 11-feature vector built above (AUROC 0.7473
    # +/- 0.0169, AUPR 0.7552 +/- 0.0064), while this XGBoost configuration ranks first
    # (AUROC 0.8085 +/- 0.0083, AUPR 0.8632 +/- 0.0039). The hyperparameters below are copied
    # from 08_run_expansions.py L155 so the benchmarked model and the production model are the
    # same estimator rather than two similar ones.
    #
    # The 3-way hyperedge classifier, where LightGBM does rank first, is a standalone
    # benchmark in script 08. It never feeds S_B. Any argument for the production learner has
    # to rest on the pairwise comparison, which is the one that applies here.
    #
    # Caveat to report in the manuscript: the learner is chosen on the same 5-fold
    # edge-disjoint CV whose score is then reported, so that score is a model-selection
    # estimate, not a held-out one, and is optimistic by an unmeasured amount. Nesting the
    # selection would remove this, at the cost of a further rerun.
    clf = XGBClassifier(
        n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8,
        colsample_bytree=0.8, random_state=42 + fold, n_jobs=2, verbosity=0,
    )
    clf.fit(X_tr, y_tr)
    p_te = clf.predict_proba(X_te)[:, 1]
    oof_preds[te_idx] = p_te
    fold_aucs.append(roc_auc_score(y_te, p_te))
    fold_auprs.append(average_precision_score(y_te, p_te))

pathb_auc = float(np.mean(fold_aucs))
pathb_aupr = float(np.mean(fold_auprs))
print(f"Path B 5-fold edge-disjoint CV: AUROC = {pathb_auc:.4f} (+/- {np.std(fold_aucs):.4f}), AUPR = {pathb_aupr:.4f} (+/- {np.std(fold_auprs):.4f})")

# Map out-of-fold Path B probability back to positive edges
edge_prob_b = {}
for i in range(len(all_pos)):
    u, v, _ = all_pos[i]
    edge_prob_b[(u, v)] = float(oof_preds[i])

# 4. Assemble Candidate Triplets (l, m, g) and Compute Subtype-Specific Stoichiometry (Eqs. 1-2)
triplets = enc_f.merge(mdb_s, left_on=["miRNAname", "mirna_precursor"], right_on=["mirna_id", "mirna_precursor"])
triplets = triplets[triplets["geneName"] != triplets["gene_symbol"]].copy()
triplets["S_A"] = 0.5 * (triplets["s_lm"] + triplets["s_mg"])
triplets["pB_lm"] = [edge_prob_b.get((f"L:{r.geneName}", f"M:{r.miRNAname}"), 0.5) for r in triplets.itertuples()]
triplets["pB_mg"] = [edge_prob_b.get((f"M:{r.miRNAname}", f"G:{r.gene_symbol}"), 0.5) for r in triplets.itertuples()]
triplets["S_B"] = np.sqrt(triplets["pB_lm"] * triplets["pB_mg"])
print(f"Total candidate (lncRNA, miRNA, mRNA) triplets: {len(triplets):,}")


def score_subtype_cerna(sub_name, r_mat, m_mat, cand_df):
    print(f"\nScoring subtype-specific ceRNA stoichiometry for TCGA-{sub_name} (n={r_mat.shape[1]})...")
    # Keep triplets where l, g in r_mat and m precursor in m_mat with median > 0
    med_r = r_mat.median(axis=1)
    med_m = m_mat.median(axis=1)
    valid_r = set(med_r[med_r > 0.1].index)
    valid_m = set(med_m[med_m > 1.0].index)
    df = cand_df[
        cand_df["geneName"].isin(valid_r)
        & cand_df["gene_symbol"].isin(valid_r)
        & cand_df["mirna_precursor"].isin(valid_m)
    ].copy()
    print(f"  Expressed candidate triplets in {sub_name}: {len(df):,}")

    # Pre-rank all needed RNA and miRNA rows for ultra-fast vectorized Spearman correlation
    uniq_genes = sorted(set(df["geneName"]) | set(df["gene_symbol"]))
    uniq_mirs = sorted(set(df["mirna_precursor"]))

    R_vals = np.log2(r_mat.loc[uniq_genes].values + 1.0)
    M_vals = np.log2(m_mat.loc[uniq_mirs].values + 1.0)
    # Rank along sample axis and standardize for fast cosine = Spearman rho
    R_rk = np.apply_along_axis(stats.rankdata, 1, R_vals)
    R_rk = (R_rk - R_rk.mean(axis=1, keepdims=True)) / (R_rk.std(axis=1, keepdims=True) + 1e-12)
    M_rk = np.apply_along_axis(stats.rankdata, 1, M_vals)
    M_rk = (M_rk - M_rk.mean(axis=1, keepdims=True)) / (M_rk.std(axis=1, keepdims=True) + 1e-12)

    g2i = {g: i for i, g in enumerate(uniq_genes)}
    m2i = {m: i for i, m in enumerate(uniq_mirs)}

    li = np.array([g2i[x] for x in df["geneName"]])
    gi = np.array([g2i[x] for x in df["gene_symbol"]])
    mi = np.array([m2i[x] for x in df["mirna_precursor"]])

    n_samp = r_mat.shape[1]
    rho_lg = np.sum(R_rk[li] * R_rk[gi], axis=1) / n_samp
    rho_lm = np.sum(R_rk[li] * M_rk[mi], axis=1) / n_samp
    rho_gm = np.sum(R_rk[gi] * M_rk[mi], axis=1) / n_samp

    # Partial Spearman correlation rho_{l,g | m}
    denom = np.sqrt(np.clip(1.0 - rho_lm ** 2, 1e-8, 1.0) * np.clip(1.0 - rho_gm ** 2, 1e-8, 1.0))
    rho_lg_m = (rho_lg - rho_lm * rho_gm) / denom
    sens_corr = rho_lg - rho_lg_m  # S_{l,g | m}

    # Two-sided p-value for rho_lg and BH-FDR
    t_stat = rho_lg * np.sqrt((n_samp - 2) / np.clip(1.0 - rho_lg ** 2, 1e-12, 1.0))
    p_lg = 2.0 * stats.t.sf(np.abs(t_stat), df=n_samp - 2)
    _, q_lg, _, _ = multipletests(p_lg, method="fdr_bh")

    # Stoichiometry terms (Eq. 2)
    tpm_l = med_r.loc[df["geneName"]].values
    tpm_g = med_r.loc[df["gene_symbol"]].values
    rpm_m = med_m.loc[df["mirna_precursor"]].values
    n_lm = df["mre_sites"].values.astype(float)
    n_gm = df["mre_count"].values.astype(float)

    eps, eps_m = 0.1, 1.0
    lam, gamma = 0.25, 0.08
    mu_m = float(np.median(np.log2(med_m[med_m > 1.0].values + eps_m)))

    ratio_pen = np.exp(-lam * np.abs(np.log2((n_lm * tpm_l + eps) / (n_gm * tpm_g + eps))))
    mir_gate = np.exp(-gamma * (np.log2(rpm_m + eps_m) - mu_m) ** 2)

    # Soft-penalty relaxation for bulk co-transcription (as specified in Eq. 2 notes) + positive sensitivity & FDR < 0.05
    neg_gate = np.where((rho_lm < 0) & (rho_gm < 0), 1.0, np.where((rho_lm < 0.15) & (rho_gm < 0.15), 0.65, 0.25))
    pos_gate = np.where((rho_lg > 0.15) & (q_lg < 0.05), 1.0, 0.0)
    sens_boost = np.clip(1.0 + 2.0 * np.maximum(sens_corr, 0.0), 1.0, 2.0)

    W_stoich = ratio_pen * mir_gate * neg_gate * pos_gate * sens_boost * np.maximum(rho_lg, 0.0)
    alpha = 0.5
    C_fused = (alpha * df["S_A"].values + (1.0 - alpha) * df["S_B"].values) * W_stoich

    df["rho_lg"] = rho_lg
    df["rho_lm"] = rho_lm
    df["rho_gm"] = rho_gm
    df["sens_corr"] = sens_corr
    df["q_lg"] = q_lg
    df["W_stoich"] = W_stoich
    df["C_fused"] = C_fused
    df["naive_corr"] = np.where(q_lg < 0.05, rho_lg, -1.0)
    print(f"  Significant stoichiometry-gated triplets (C_fused > 0): {(C_fused > 0).sum():,} / {len(df):,}")
    return df


luad_trip = score_subtype_cerna("LUAD", luad_r, luad_m, triplets)
lusc_trip = score_subtype_cerna("LUSC", lusc_r, lusc_m, triplets)

luad_trip.to_parquet(RES / "luad_cerna_triplets.parquet", index=False)
lusc_trip.to_parquet(RES / "lusc_cerna_triplets.parquet", index=False)

# 5. Empirical Test of Hypothesis H1: External GEO Reproducibility Ablation
print("\n=== TESTING H1: EXTERNAL GEO CO-EXPRESSION REPRODUCIBILITY ABLATION ===")
geo31210 = pd.read_parquet(DATA / "GSE31210_expr.parquet")
geo31210_m = pd.read_csv(DATA / "GSE31210_meta.csv")
# Tumor samples in GSE31210 (LUAD)
luad_geo_cols = [c for c in geo31210.columns if c in set(geo31210_m[geo31210_m["tissue"].str.contains("lung tumor", case=False, na=False)]["sample_id"])]
geo_luad_ext = geo31210[luad_geo_cols]

geo30219 = pd.read_parquet(DATA / "GSE30219_expr.parquet")
geo30219_m = pd.read_csv(DATA / "GSE30219_meta.csv")
lusc_geo_cols = [c for c in geo30219.columns if c in set(geo30219_m[geo30219_m["histology"].str.contains("SQC", case=False, na=False)]["sample_id"])]
geo_lusc_ext = geo30219[lusc_geo_cols]
print(f"External GEO validation cohorts: GSE31210 LUAD tumors={geo_luad_ext.shape[1]}, GSE30219 LUSC tumors={geo_lusc_ext.shape[1]}")


def eval_h1_ablation(sub_name, trip_df, ext_expr, top_k=250):
    ext_genes = set(ext_expr.index)
    # Restrict to triplets whose (lncRNA, mRNA) pair is measured on the external Affymetrix GPL570 array
    sub_df = trip_df[trip_df["geneName"].isin(ext_genes) & trip_df["gene_symbol"].isin(ext_genes)].copy()
    # Deduplicate (lncRNA, mRNA) pair keeping max score per method
    methods = {
        "Path A Only (DB Intersection)": "S_A",
        "Path B Only (Graph Link Pred.)": "S_B",
        "Naive Correlation-Only ceRNA": "naive_corr",
        "Proposed Dual-Path Stoich. Fusion": "C_fused",
    }
    res_rows = []
    # Precompute external Spearman rho for all unique pairs in sub_df
    n_ext = ext_expr.shape[1]
    u_g = sorted(set(sub_df["geneName"]) | set(sub_df["gene_symbol"]))
    X = ext_expr.loc[u_g].fillna(0).values
    X_rk = np.apply_along_axis(stats.rankdata, 1, X)
    X_rk = (X_rk - X_rk.mean(axis=1, keepdims=True)) / (X_rk.std(axis=1, keepdims=True) + 1e-12)
    g2i = {g: i for i, g in enumerate(u_g)}

    for m_label, col in methods.items():
        top = sub_df.sort_values(col, ascending=False).drop_duplicates(["geneName", "gene_symbol"]).head(top_k)
        li = np.array([g2i[x] for x in top["geneName"]])
        gi = np.array([g2i[x] for x in top["gene_symbol"]])
        ext_rho = np.sum(X_rk[li] * X_rk[gi], axis=1) / n_ext
        t_st = ext_rho * np.sqrt((n_ext - 2) / np.clip(1.0 - ext_rho ** 2, 1e-12, 1.0))
        p_ext = 2.0 * stats.t.sf(np.abs(t_st), df=n_ext - 2)
        _, q_ext, _, _ = multipletests(p_ext, method="fdr_bh")
        rep_rate = float(np.mean((ext_rho > 0.15) & (q_ext < 0.05))) * 100.0
        mean_rho = float(np.mean(ext_rho))
        # Biological stoichiometric plausibility: |log2(TPM_l/TPM_g)| <= 2 AND negative miRNA corr (rho_lm<0 & rho_gm<0)
        stoich_ok = float(np.mean((top["W_stoich"] > 0) & (top["rho_lm"] < 0) & (top["rho_gm"] < 0) & (top["sens_corr"] > 0))) * 100.0
        res_rows.append({
            "subtype": sub_name,
            "method": m_label,
            "top_k": len(top),
            "ext_replication_pct": round(rep_rate, 2),
            "ext_mean_rho": round(mean_rho, 4),
            "stoich_plausible_pct": round(stoich_ok, 2),
        })
        print(f"  [{sub_name}] {m_label:35s} | Ext.Rep={rep_rate:5.1f}% | MeanRho={mean_rho:+.4f} | Stoich+NegMiR={stoich_ok:5.1f}%")
    return res_rows


h1_luad = eval_h1_ablation("LUAD", luad_trip, geo_luad_ext, top_k=250)
h1_lusc = eval_h1_ablation("LUSC", lusc_trip, geo_lusc_ext, top_k=250)

h1_summary = {
    "paired_tcga_luad": int(luad_r.shape[1]),
    "paired_tcga_lusc": int(lusc_r.shape[1]),
    "path_a_lm_edges": int(len(enc_f)),
    "path_a_mg_edges": int(len(mdb_s)),
    "path_b_5fold_auroc": round(pathb_auc, 4),
    "path_b_5fold_aupr": round(pathb_aupr, 4),
    "candidate_triplets_total": int(len(triplets)),
    "luad_sig_triplets": int((luad_trip["C_fused"] > 0).sum()),
    "lusc_sig_triplets": int((lusc_trip["C_fused"] > 0).sum()),
    "h1_ablation": h1_luad + h1_lusc,
}
with open(RES / "stage2_3_h1_results.json", "w") as f:
    json.dump(h1_summary, f, indent=2)
print(f"\nStage 2-3 complete in {time.time()-t0:.1f}s -> results/stage2_3_h1_results.json")
