import concurrent.futures
import json
import math
import pathlib
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd
from lifelines import CoxPHFitter, KaplanMeierFitter
from lifelines.statistics import logrank_test
from lifelines.utils import concordance_index
from lightgbm import LGBMClassifier, LGBMRegressor
from scipy import stats
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

warnings.filterwarnings("ignore")

UA = "LungCeRNA-Pareto-siRNA/1.0 (+https://github.com/smalakar-is-here/LungCeRNA-Pareto-siRNA)"
ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
RES = ROOT / "results"
SIRNA_DIR = DATA / "project_data/04_sirna_benchmarks"

t0 = time.time()
print("====================================================================")
print("RUNNING EMPIRICAL EXPANSIONS A, B, AND C (100% REAL PUBLIC DATA)")
print("====================================================================")

# ====================================================================
# EXPANSION A: PATH B 4-MODEL COMPARISON + 3-WAY HYPEREDGE BENCHMARK
# ====================================================================
print("\n[Expansion A] Path B 4-Model + Ensemble & 3-Way Hyperedge Link Prediction...")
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


def align_paired(rna_df, mir_df, rna_meta, mir_meta):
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


luad_r, luad_m = align_paired(luad_rna, luad_mir, luad_rna_s, luad_mir_s)
lusc_r, lusc_m = align_paired(lusc_rna, lusc_mir, lusc_rna_s, lusc_mir_s)

expr_genes = set(luad_r.index[luad_r.median(axis=1) > 0.2]) | set(lusc_r.index[lusc_r.median(axis=1) > 0.2])
expr_mirs = set(luad_m.index[luad_m.median(axis=1) > 1.0]) | set(lusc_m.index[lusc_m.median(axis=1) > 1.0])

enc_f = encori[encori["geneName"].isin(expr_genes) & encori["mirna_precursor"].isin(expr_mirs)].copy()
mdb_f = mirdb[(mirdb["mirdb_score"] >= 90.0) & mirdb["gene_symbol"].isin(expr_genes) & mirdb["mirna_precursor"].isin(expr_mirs)].copy()
shared_mirs = set(enc_f["miRNAname"])
mdb_s = mdb_f[mdb_f["mirna_id"].isin(shared_mirs)].copy()

pos_lm = [(f"L:{r.geneName}", f"M:{r.miRNAname}", 0) for r in enc_f.itertuples()]
pos_mg = [(f"M:{r.mirna_id}", f"G:{r.gene_symbol}", 1) for r in mdb_s.itertuples()]
all_pos = pos_lm + pos_mg
nodes = sorted(set([u for u, v, _ in all_pos] + [v for u, v, _ in all_pos]))
node2idx = {n: i for i, n in enumerate(nodes)}
N_nodes = len(nodes)

rng = np.random.default_rng(42)
pos_set = set((u, v) for u, v, _ in all_pos)
l_nodes = [n for n in nodes if n.startswith("L:")]
m_nodes = [n for n in nodes if n.startswith("M:")]
g_nodes = [n for n in nodes if n.startswith("G:")]

neg_edges = []
while len(neg_edges) < len(pos_lm):
    u, v = l_nodes[rng.integers(len(l_nodes))], m_nodes[rng.integers(len(m_nodes))]
    if (u, v) not in pos_set:
        neg_edges.append((u, v, 0))
while len(neg_edges) < len(pos_lm) + len(pos_mg):
    u, v = m_nodes[rng.integers(len(m_nodes))], g_nodes[rng.integers(len(g_nodes))]
    if (u, v) not in pos_set:
        neg_edges.append((u, v, 1))

all_edges = [(u, v, et, 1) for u, v, et in all_pos] + [(u, v, et, 0) for u, v, et in neg_edges]
y_all = np.array([x[3] for x in all_edges], dtype=int)
kf = KFold(n_splits=5, shuffle=True, random_state=42)

model_names = ["LogisticRegression", "RandomForest", "XGBoost", "LightGBM", "LightGBM+MLP Ensemble"]
pairwise_aucs = {m: [] for m in model_names}
pairwise_auprs = {m: [] for m in model_names}

for fold, (tr_idx, te_idx) in enumerate(kf.split(all_edges), 1):
    tr_pos = [all_edges[i] for i in tr_idx if all_edges[i][3] == 1]
    rows_i, cols_i = [], []
    deg = np.zeros(N_nodes, dtype=np.float32)
    for u, v, _, _ in tr_pos:
        ui, vi = node2idx[u], node2idx[v]
        rows_i.extend([ui, vi]); cols_i.extend([vi, ui])
        deg[ui] += 1; deg[vi] += 1
    adj = csr_matrix((np.ones(len(rows_i), dtype=np.float32), (rows_i, cols_i)), shape=(N_nodes, N_nodes))
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
    adj_norm = adj.multiply(inv_sqrt[:, None]).multiply(inv_sqrt[None, :]).tocsr()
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
            feats[j] = [dot, cos, l1, l2, p3, np.log1p(du), np.log1p(dv), np.log1p(du * dv), du / (dv + 1.0), np.abs(du - dv), float(et)]
        return feats

    X_tr, y_tr = featurize(tr_idx), y_all[tr_idx]
    X_te, y_te = featurize(te_idx), y_all[te_idx]
    sc = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

    preds = {}
    lr = LogisticRegression(C=1.0, max_iter=300, random_state=42 + fold).fit(X_tr_s, y_tr)
    preds["LogisticRegression"] = lr.predict_proba(X_te_s)[:, 1]

    rf = RandomForestClassifier(n_estimators=150, max_depth=12, random_state=42 + fold, n_jobs=2).fit(X_tr, y_tr)
    preds["RandomForest"] = rf.predict_proba(X_te)[:, 1]

    xgb = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, random_state=42 + fold, n_jobs=2, verbosity=0).fit(X_tr, y_tr)
    preds["XGBoost"] = xgb.predict_proba(X_te)[:, 1]

    lgb = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, random_state=42 + fold, verbose=-1, n_jobs=2).fit(X_tr, y_tr)
    preds["LightGBM"] = lgb.predict_proba(X_te)[:, 1]

    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=80, early_stopping=True, random_state=42 + fold).fit(X_tr_s, y_tr)
    preds["LightGBM+MLP Ensemble"] = 0.70 * preds["LightGBM"] + 0.30 * mlp.predict_proba(X_te_s)[:, 1]

    for m in model_names:
        pairwise_aucs[m].append(roc_auc_score(y_te, preds[m]))
        pairwise_auprs[m].append(average_precision_score(y_te, preds[m]))

pairwise_summary = {}
for m in model_names:
    pairwise_summary[m] = {
        "auroc_mean": round(float(np.mean(pairwise_aucs[m])), 4),
        "auroc_std": round(float(np.std(pairwise_aucs[m])), 4),
        "aupr_mean": round(float(np.mean(pairwise_auprs[m])), 4),
        "aupr_std": round(float(np.std(pairwise_auprs[m])), 4),
    }
    print(f"  Pairwise 5-Fold CV | {m:22s}: AUROC={pairwise_summary[m]['auroc_mean']:.4f} (+/-{pairwise_summary[m]['auroc_std']:.4f}), AUPR={pairwise_summary[m]['aupr_mean']:.4f} (+/-{pairwise_summary[m]['aupr_std']:.4f})")

# Direct 3-Way (l, m, g) Hyperedge Classification (Strict Edge-Disjoint 5-Fold CV, Zero S_B Circularity)
luad_trips = pd.read_parquet(RES / "luad_cerna_triplets.parquet")
luad_trips["C_pathA_only"] = luad_trips["S_A"] * luad_trips["W_stoich"]
pos_h = luad_trips[luad_trips["C_pathA_only"] > 0].sort_values("C_pathA_only", ascending=False).head(3000)
pos_hyper = [(f"L:{r.geneName}", f"M:{r.miRNAname}", f"G:{r.gene_symbol}") for r in pos_h.itertuples() if f"L:{r.geneName}" in node2idx and f"M:{r.miRNAname}" in node2idx and f"G:{r.gene_symbol}" in node2idx]
pos_hyper_set = set(pos_hyper)

# Hard negative hyperedges: same miRNA m, but one leg corrupted (not in pos_set)
neg_hyper = []
rng_h = np.random.default_rng(123)
for l, m, g in pos_hyper:
    if rng_h.random() < 0.5:
        for _ in range(20):
            g_neg = g_nodes[rng_h.integers(len(g_nodes))]
            if (m, g_neg) not in pos_set and (l, m, g_neg) not in pos_hyper_set:
                neg_hyper.append((l, m, g_neg))
                break
    else:
        for _ in range(20):
            l_neg = l_nodes[rng_h.integers(len(l_nodes))]
            if (l_neg, m) not in pos_set and (l_neg, m, g) not in pos_hyper_set:
                neg_hyper.append((l_neg, m, g))
                break

all_hyper = [(l, m, g, 1) for l, m, g in pos_hyper] + [(l, m, g, 0) for l, m, g in neg_hyper]
y_h = np.array([x[3] for x in all_hyper], dtype=int)
kf_h = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
hyper_aucs = {m: [] for m in model_names}
hyper_auprs = {m: [] for m in model_names}

for fold, (tr_i, te_i) in enumerate(kf_h.split(all_hyper, y_h), 1):
    # Remove ALL legs belonging exclusively to positive test hyperedges from training graph!
    te_pos_legs = set()
    for idx in te_i:
        if all_hyper[idx][3] == 1:
            l, m, g, _ = all_hyper[idx]
            te_pos_legs.add((l, m))
            te_pos_legs.add((m, g))
    tr_pos_legs = set()
    for idx in tr_i:
        if all_hyper[idx][3] == 1:
            l, m, g, _ = all_hyper[idx]
            tr_pos_legs.add((l, m))
            tr_pos_legs.add((m, g))
    # Strict zero-leakage holdout: remove ALL test hyperedge legs from adjacency before SVD/propagation
    tr_edges_graph = [(u, v) for u, v, _ in all_pos if (u, v) not in te_pos_legs]

    rows_i, cols_i = [], []
    deg = np.zeros(N_nodes, dtype=np.float32)
    for u, v in tr_edges_graph:
        ui, vi = node2idx[u], node2idx[v]
        rows_i.extend([ui, vi]); cols_i.extend([vi, ui])
        deg[ui] += 1; deg[vi] += 1
    adj = csr_matrix((np.ones(len(rows_i), dtype=np.float32), (rows_i, cols_i)), shape=(N_nodes, N_nodes))
    inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1.0)), 0.0)
    adj_norm = adj.multiply(inv_sqrt[:, None]).multiply(inv_sqrt[None, :]).tocsr()
    adj2 = (adj_norm @ adj_norm).tocsr()
    adj3 = (adj2 @ adj_norm).tocsr()
    svd = TruncatedSVD(n_components=48, random_state=100 + fold)
    emb = svd.fit_transform(adj_norm + 0.5 * adj2)

    def featurize_hyper(indices):
        feats = np.zeros((len(indices), 15), dtype=np.float32)
        for j, idx in enumerate(indices):
            l, m, g, _ = all_hyper[idx]
            li, mi, gi = node2idx[l], node2idx[m], node2idx[g]
            el, em, eg = emb[li], emb[mi], emb[gi]
            nl, nm, ng = float(np.linalg.norm(el) + 1e-8), float(np.linalg.norm(em) + 1e-8), float(np.linalg.norm(eg) + 1e-8)
            cos_lm = float(np.dot(el, em)) / (nl * nm)
            cos_mg = float(np.dot(em, eg)) / (nm * ng)
            cos_lg = float(np.dot(el, eg)) / (nl * ng)
            l2_lm = float(np.linalg.norm(el - em))
            l2_mg = float(np.linalg.norm(em - eg))
            l2_lg = float(np.linalg.norm(el - eg))
            p3_lm = float(adj3[li, mi])
            p3_mg = float(adj3[mi, gi])
            p2_lg = float(adj2[li, gi])
            dl, dm, dg = deg[li], deg[mi], deg[gi]
            feats[j] = [
                cos_lm, cos_mg, cos_lg,
                min(cos_lm, cos_mg), cos_lm * cos_mg,
                l2_lm, l2_mg, l2_lg,
                p3_lm, p3_mg, p2_lg,
                np.log1p(dl), np.log1p(dm), np.log1p(dg), np.log1p(dl * dg)
            ]
        return feats

    X_tr, y_tr = featurize_hyper(tr_i), y_h[tr_i]
    X_te, y_te = featurize_hyper(te_i), y_h[te_i]
    sc = StandardScaler().fit(X_tr)
    X_tr_s, X_te_s = sc.transform(X_tr), sc.transform(X_te)

    hp = {}
    hp["LogisticRegression"] = LogisticRegression(C=1.0, max_iter=300, random_state=42 + fold).fit(X_tr_s, y_tr).predict_proba(X_te_s)[:, 1]
    hp["RandomForest"] = RandomForestClassifier(n_estimators=150, max_depth=10, random_state=42 + fold, n_jobs=2).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    hp["XGBoost"] = XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.05, subsample=0.8, random_state=42 + fold, n_jobs=2, verbosity=0).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    hp["LightGBM"] = LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=20, random_state=42 + fold, verbose=-1, n_jobs=2).fit(X_tr, y_tr).predict_proba(X_te)[:, 1]
    mlp_h = MLPClassifier(hidden_layer_sizes=(48, 24), max_iter=80, early_stopping=True, random_state=42 + fold).fit(X_tr_s, y_tr)
    hp["LightGBM+MLP Ensemble"] = 0.70 * hp["LightGBM"] + 0.30 * mlp_h.predict_proba(X_te_s)[:, 1]

    for m in model_names:
        hyper_aucs[m].append(roc_auc_score(y_te, hp[m]))
        hyper_auprs[m].append(average_precision_score(y_te, hp[m]))

hyper_summary = {}
for m in model_names:
    hyper_summary[m] = {
        "auroc_mean": round(float(np.mean(hyper_aucs[m])), 4),
        "auroc_std": round(float(np.std(hyper_aucs[m])), 4),
        "aupr_mean": round(float(np.mean(hyper_auprs[m])), 4),
        "aupr_std": round(float(np.std(hyper_auprs[m])), 4),
    }
    print(f"  3-Way Hyperedge CV | {m:22s}: AUROC={hyper_summary[m]['auroc_mean']:.4f} (+/-{hyper_summary[m]['auroc_std']:.4f}), AUPR={hyper_summary[m]['aupr_mean']:.4f} (+/-{hyper_summary[m]['aupr_std']:.4f})")

exp_a = {
    "n_nodes": N_nodes,
    "n_pos_edges": len(all_pos),
    "n_hyperedges_pos": len(pos_hyper),
    "n_hyperedges_neg": len(neg_hyper),
    "pairwise_5fold_cv": pairwise_summary,
    "hyperedge_3way_5fold_cv": hyper_summary,
}
with open(RES / "expansion_pathb_hyperedge.json", "w") as f:
    json.dump(exp_a, f, indent=2)

# ====================================================================
# EXPANSION B: KAPLAN-MEIER SURVIVAL CURVES & PARETO WEIGHT SENSITIVITY
# ====================================================================
print("\n[Expansion B] Kaplan-Meier Survival Curves & Pareto Weight Sensitivity...")
gtex_df = pd.read_csv(DATA / "gtex_v8_normal_lung_tpm.csv").set_index("gene")["gtex_lung_tpm"]
h2_res = json.load(open(RES / "stage4_5_h2_results.json"))


def load_geo_surv(name, subtype):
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
        # Mirrors load_geo_survival in 04_stage4_5_pareto_hubs_h2.py so the LUSC weight sweep
        # below uses the same two external cohorts the H2 table reports for LUSC.
        hist_pat = "ADC" if subtype == "LUAD" else "SCC"
        sub = meta[(meta["tissue_type"].str.lower() == "tumor") & (meta["cell_type"].str.upper().str.strip() == hist_pat)].copy()
        sub["time"] = pd.to_numeric(sub["overall_survival"], errors="coerce") * 30.4375
        sub["event"] = (sub["status"].str.lower().str.strip() == "deceased").astype(int)
    sub = sub.dropna(subset=["time", "event"])
    sub = sub[sub["time"] > 0]
    cols = [c for c in sub["sample_id"] if c in expr.columns]
    sub = sub[sub["sample_id"].isin(cols)].drop_duplicates("sample_id").set_index("sample_id")
    return expr[sub.index], sub[["time", "event"]]


def extract_km_curve(times_days, events, risk_scores, max_years=10.0):
    med = float(np.median(risk_scores))
    hi = risk_scores >= med
    lo = ~hi
    t_yr = np.asarray(times_days, dtype=float) / 365.25
    e = np.asarray(events, dtype=int)
    lr = logrank_test(t_yr[hi], t_yr[lo], e[hi], e[lo])
    ci = float(concordance_index(t_yr, -risk_scores, e))

    # Cox HR for high vs low risk group
    cph_b = CoxPHFitter(penalizer=0.01)
    cph_b.fit(pd.DataFrame({"T": t_yr, "E": e, "hi": hi.astype(float)}), duration_col="T", event_col="E")
    hr_hi = float(np.exp(cph_b.params_["hi"]))

    grid = np.linspace(0.0, max_years, 81)
    km_hi = KaplanMeierFitter().fit(t_yr[hi], e[hi])
    km_lo = KaplanMeierFitter().fit(t_yr[lo], e[lo])
    s_hi = [round(float(km_hi.predict(x)), 4) for x in grid]
    s_lo = [round(float(km_lo.predict(x)), 4) for x in grid]
    med_hi = float(km_hi.median_survival_time_) if np.isfinite(km_hi.median_survival_time_) else None
    med_lo = float(km_lo.median_survival_time_) if np.isfinite(km_lo.median_survival_time_) else None
    return {
        "n_total": int(len(e)),
        "n_events": int(e.sum()),
        "n_high": int(hi.sum()),
        "n_low": int(lo.sum()),
        "c_index": round(ci, 4),
        "logrank_p": float(lr.p_value),
        "hr_high_vs_low": round(hr_hi, 3),
        "median_os_high_yr": round(med_hi, 2) if med_hi is not None else None,
        "median_os_low_yr": round(med_lo, 2) if med_lo is not None else None,
        "time_years": [round(float(x), 3) for x in grid],
        "surv_high": s_hi,
        "surv_low": s_lo,
    }


# Load TCGA-LUAD survival + expression
luad_smeta = pd.read_csv(DATA / "tcga_luad_rna_samples.csv")
luad_clin = pd.read_csv(DATA / "tcga_luad_survival_complete.csv").dropna(subset=["os_days", "os_event"]).drop_duplicates("submitter_id")
luad_clin = luad_clin[luad_clin["os_days"] > 0]
t_meta = luad_smeta[luad_smeta["sample_type"] == "Primary Tumor"].drop_duplicates("case_submitter_id")
t_meta = t_meta[t_meta["sample_submitter_id"].isin(luad_rna.columns)]
m_t = t_meta.merge(luad_clin, left_on="case_submitter_id", right_on="submitter_id")
X_luad = np.log2(luad_rna[m_t["sample_submitter_id"].tolist()].copy() + 1.0)
X_luad.columns = m_t["case_submitter_id"].tolist()
surv_luad = pd.DataFrame({"time": m_t["os_days"].values, "event": m_t["os_event"].astype(int).values}, index=m_t["case_submitter_id"].tolist())

luad_scores_df = pd.read_csv(RES / "luad_pareto_hub_scores.csv", index_col=0)
pareto_luad_panel = luad_scores_df.sort_values("H_pareto", ascending=False).head(15).index.tolist()

# Same for LUSC, so the Pareto weight sweep below can cover both subtypes. It previously ran
# on LUAD only, which left open whether the weaker LUSC survival result is a property of the
# default weights or of the subtype.
lusc_smeta = pd.read_csv(DATA / "tcga_lusc_rna_samples.csv")
lusc_clin = pd.read_csv(DATA / "tcga_lusc_survival_complete.csv").dropna(subset=["os_days", "os_event"]).drop_duplicates("submitter_id")
lusc_clin = lusc_clin[lusc_clin["os_days"] > 0]
t_meta_sq = lusc_smeta[lusc_smeta["sample_type"] == "Primary Tumor"].drop_duplicates("case_submitter_id")
t_meta_sq = t_meta_sq[t_meta_sq["sample_submitter_id"].isin(lusc_rna.columns)]
m_sq = t_meta_sq.merge(lusc_clin, left_on="case_submitter_id", right_on="submitter_id")
X_lusc = np.log2(lusc_rna[m_sq["sample_submitter_id"].tolist()].copy() + 1.0)
X_lusc.columns = m_sq["case_submitter_id"].tolist()
surv_lusc = pd.DataFrame({"time": m_sq["os_days"].values, "event": m_sq["os_event"].astype(int).values}, index=m_sq["case_submitter_id"].tolist())
lusc_scores_df = pd.read_csv(RES / "lusc_pareto_hub_scores.csv", index_col=0)
pareto_lusc_panel = lusc_scores_df.sort_values("H_pareto", ascending=False).head(15).index.tolist()

# 1. TCGA-LUAD 5-fold Out-Of-Fold KM curve (strictly re-selecting top-15 Pareto panel INSIDE each fold!)
n_meta_luad = luad_smeta[luad_smeta["sample_type"] == "Solid Tissue Normal"].drop_duplicates("case_submitter_id")
n_meta_luad = n_meta_luad[n_meta_luad["sample_submitter_id"].isin(luad_rna.columns)]
X_luad_norm = np.log2(luad_rna[n_meta_luad["sample_submitter_id"].tolist()].copy() + 1.0)
cand_genes_luad = [g for g in luad_scores_df.index if g in X_luad.index]
gtex_cand_luad = gtex_df.reindex(cand_genes_luad).fillna(0.0)
safe_cand_luad = -np.log2(1.0 + gtex_cand_luad)
topo_cand_luad = luad_scores_df.loc[cand_genes_luad, "topo_cerna"]

def _zn(s):
    lo, hi = float(s.min()), float(s.max())
    return pd.Series(0.5, index=s.index) if hi - lo < 1e-12 else (s - lo) / (hi - lo)

def _univ_cox_vec(X_df, times, events):
    order = np.argsort(-times.values.astype(float))
    e = events.values.astype(float)[order]
    M = X_df.values[:, order].astype(np.float64)
    Z = (M - M.mean(axis=1, keepdims=True)) / (M.std(axis=1, keepdims=True) + 1e-8)
    rn = np.arange(1, Z.shape[1] + 1, dtype=np.float64)
    c1 = np.cumsum(Z, axis=1) / rn
    c2 = np.cumsum(Z * Z, axis=1) / rn
    var = np.maximum(c2 - c1 * c1, 1e-8)
    U = np.sum((Z - c1) * e[None, :], axis=1)
    I = np.sum(var * e[None, :], axis=1)
    return pd.Series(np.exp(np.clip(U / (I + 1e-8), -3, 3)), index=X_df.index)

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_risk_luad = np.zeros(len(surv_luad), dtype=float)
for tr_i, te_i in skf.split(X_luad.T, surv_luad["event"]):
    tr_ids, te_ids = surv_luad.index[tr_i], surv_luad.index[te_i]
    tr_X_sub = X_luad[tr_ids]
    f_lfc = tr_X_sub.loc[cand_genes_luad].mean(axis=1) - X_luad_norm.loc[cand_genes_luad].mean(axis=1)
    f_hr = _univ_cox_vec(tr_X_sub.loc[cand_genes_luad], surv_luad.loc[tr_ids, "time"], surv_luad.loc[tr_ids, "event"])
    f_onco = (f_lfc > 0.3) & (f_hr > 1.0) & (gtex_cand_luad < 50.0)
    f_H = np.where(
        f_onco,
        0.35 * _zn(np.log1p(topo_cand_luad))
        + 0.40 * _zn(np.maximum(0.0, np.log(np.clip(f_hr, 0.5, 5.0))) * np.maximum(0.0, f_lfc))
        + 0.25 * _zn(safe_cand_luad),
        -1.0,
    )
    fold_panel = pd.Series(f_H, index=cand_genes_luad).sort_values(ascending=False).head(15).index.tolist()
    tr_mat = X_luad.loc[fold_panel, tr_ids].T
    mu, sd = tr_mat.mean(axis=0), tr_mat.std(axis=0).replace(0, 1.0)
    tr_z = (tr_mat - mu) / sd
    tr_z["T"] = surv_luad.loc[tr_ids, "time"].values
    tr_z["E"] = surv_luad.loc[tr_ids, "event"].values
    te_z = (X_luad.loc[fold_panel, te_ids].T - mu) / sd
    cph = CoxPHFitter(penalizer=1.0).fit(tr_z, duration_col="T", event_col="E")
    oof_risk_luad[te_i] = cph.predict_partial_hazard(te_z).values

km_results = {}
km_results["TCGA_LUAD_OOF"] = extract_km_curve(surv_luad["time"].values, surv_luad["event"].values, oof_risk_luad, max_years=10.0)
print(f"  KM TCGA-LUAD (5-fold OOF, n={km_results['TCGA_LUAD_OOF']['n_total']}): C={km_results['TCGA_LUAD_OOF']['c_index']:.4f}, HR={km_results['TCGA_LUAD_OOF']['hr_high_vs_low']:.2f}, log-rank p={km_results['TCGA_LUAD_OOF']['logrank_p']:.2e}")

# 2. External GEO cohorts (zero-shot from TCGA-LUAD model)
for gname, sub in [("GSE31210", "LUAD"), ("GSE30219", "LUAD")]:
    g_expr, g_surv = load_geo_surv(gname, sub)
    common = [g for g in pareto_luad_panel if g in X_luad.index and g in g_expr.index]
    tr_mat = X_luad.loc[common].T
    tr_z = (tr_mat - tr_mat.mean(axis=0)) / tr_mat.std(axis=0).replace(0, 1.0)
    tr_z["T"] = surv_luad.loc[tr_z.index, "time"].values
    tr_z["E"] = surv_luad.loc[tr_z.index, "event"].values
    cph = CoxPHFitter(penalizer=1.0).fit(tr_z, duration_col="T", event_col="E")
    te_mat = g_expr.loc[common].T
    te_z = ((te_mat - te_mat.mean(axis=0)) / te_mat.std(axis=0).replace(0, 1.0)).fillna(0.0)
    risk = cph.predict_partial_hazard(te_z).values
    key = f"{gname}_{sub}"
    km_results[key] = extract_km_curve(g_surv["time"].values, g_surv["event"].values, risk, max_years=10.0)
    print(f"  KM {key:14s} (Zero-Shot, n={km_results[key]['n_total']}): C={km_results[key]['c_index']:.4f}, HR={km_results[key]['hr_high_vs_low']:.2f}, log-rank p={km_results[key]['logrank_p']:.2e}")

# 3. Pareto Weight Sensitivity Sweep (LUAD and LUSC)
weight_configs = [
    ("Default (0.35, 0.40, 0.25)", 0.35, 0.40, 0.25),
    ("Uniform (0.33, 0.34, 0.33)", 0.33, 0.34, 0.33),
    ("Topology-Heavy (0.50, 0.30, 0.20)", 0.50, 0.30, 0.20),
    ("Prognosis-Heavy (0.20, 0.60, 0.20)", 0.20, 0.60, 0.20),
    ("Safety-Heavy (0.25, 0.25, 0.50)", 0.25, 0.25, 0.50),
    ("Clinical-Safety (0.15, 0.45, 0.40)", 0.15, 0.45, 0.40),
]


def run_weight_sweep(sub_name, scores_df, default_panel, X_tr, surv_tr, ext_cohorts):
    """Sweep the Eq. 3 objective weights and re-evaluate zero-shot external concordance.

    ext_cohorts is a list of (label, expr, surv). Both the training and the test matrix are
    z-scored within their own cohort, because training is TCGA RNA-seq and the test cohorts
    are GEO microarray.
    """
    onco_mask = scores_df["onco_eligible"].astype(bool)
    default_set = set(default_panel)
    rows = []
    for cname, wT, wP, wS in weight_configs:
        score_w = np.where(onco_mask, wT * scores_df["T_norm"] + wP * scores_df["P_norm"] + wS * scores_df["S_norm"], -1.0)
        panel = scores_df.assign(Hw=score_w).sort_values("Hw", ascending=False).head(15).index.tolist()
        jacc = len(set(panel) & default_set) / len(set(panel) | default_set)
        med_gtex = float(scores_df.loc[panel, "gtex_lung_tpm"].median())
        row = {"subtype": sub_name, "config": cname, "w_T": wT, "w_P": wP, "w_S": wS}
        ext_cs = []
        for label, ge, gs in ext_cohorts:
            cm = [g for g in panel if g in X_tr.index and g in ge.index]
            if len(cm) < 3:
                row[f"ext_{label}_c"] = None
                continue
            trm = X_tr.loc[cm].T
            trz = (trm - trm.mean(axis=0)) / trm.std(axis=0).replace(0, 1.0)
            trz["T"] = surv_tr.loc[trz.index, "time"].values
            trz["E"] = surv_tr.loc[trz.index, "event"].values
            cph = CoxPHFitter(penalizer=1.0).fit(trz, duration_col="T", event_col="E")
            tem = ge.loc[cm].T
            tez = ((tem - tem.mean(axis=0)) / tem.std(axis=0).replace(0, 1.0)).fillna(0.0)
            rk = cph.predict_partial_hazard(tez).values
            c = float(concordance_index(gs["time"].values, -rk, gs["event"].values))
            row[f"ext_{label}_c"] = round(c, 4)
            ext_cs.append(c)
        row["ext_mean_c"] = round(float(np.mean(ext_cs)), 4) if ext_cs else None
        row["gtex_median_tpm"] = round(med_gtex, 2)
        row["jaccard_vs_default"] = round(jacc, 3)
        row["top5"] = panel[:5]
        rows.append(row)
        print(f"  Sensitivity [{sub_name}] | {cname:34s}: Ext-Mean C={row['ext_mean_c']}, GTEx Med={med_gtex:.2f} TPM, Jaccard={jacc:.2f}")
    return rows


g31_e, g31_s = load_geo_surv("GSE31210", "LUAD")
g30_e, g30_s = load_geo_surv("GSE30219", "LUAD")
sens_rows = run_weight_sweep(
    "LUAD", luad_scores_df, pareto_luad_panel, X_luad, surv_luad,
    [("gse31210", g31_e, g31_s), ("gse30219", g30_e, g30_s)],
)

# LUSC uses the same two external cohorts the H2 table reports for it.
g30sq_e, g30sq_s = load_geo_surv("GSE30219", "LUSC")
g19sq_e, g19sq_s = load_geo_surv("GSE19188", "LUSC")
sens_rows_lusc = run_weight_sweep(
    "LUSC", lusc_scores_df, pareto_lusc_panel, X_lusc, surv_lusc,
    [("gse30219", g30sq_e, g30sq_s), ("gse19188", g19sq_e, g19sq_s)],
)

with open(RES / "expansion_km_sensitivity.json", "w") as f:
    json.dump({
        "km_curves": km_results,
        "pareto_weight_sensitivity": sens_rows,
        "pareto_weight_sensitivity_lusc": sens_rows_lusc,
    }, f, indent=2)

# ====================================================================
# EXPANSION C: 200-TRANSCRIPT GTEx 3'-UTROME + siDirect 2.0 Tm + BETA SWEEP
# ====================================================================
print("\n[Expansion C] Expanded ~200-Transcript GTEx Normal-Lung 3'-UTRome + Seed Tm + Beta Sweep...")

# RNA/RNA Nearest-Neighbor thermodynamic parameters (Xia et al. 1998, kcal/mol & cal/(mol*K))
# Used by siDirect 2.0 (Naito et al., 2009) for seed-duplex Tm calculation!
NN_DH = {
    "AA": -6.82, "UU": -6.82, "AU": -9.38, "UA": -7.69,
    "CU": -10.48, "AG": -10.48, "CA": -10.44, "UG": -10.44,
    "GU": -11.40, "AC": -11.40, "GA": -12.44, "UC": -12.44,
    "CG": -10.64, "GG": -13.39, "CC": -13.39, "GC": -14.88,
}
NN_DS = {
    "AA": -19.0, "UU": -19.0, "AU": -26.7, "UA": -20.5,
    "CU": -27.1, "AG": -27.1, "CA": -26.9, "UG": -26.9,
    "GU": -29.5, "AC": -29.5, "GA": -32.5, "UC": -32.5,
    "CG": -26.7, "GG": -32.7, "CC": -32.7, "GC": -36.9,
}
NN_DG = {
    "AA": -0.93, "UU": -0.93, "AU": -1.10, "UA": -1.33,
    "CU": -2.08, "AG": -2.08, "CA": -2.11, "UG": -2.11,
    "GU": -2.24, "AC": -2.24, "GA": -2.35, "UC": -2.35,
    "CG": -2.36, "GG": -3.26, "CC": -3.26, "GC": -3.42,
}
BASES = ["A", "U", "G", "C"]
DIMERS = [a + b for a in BASES for b in BASES]
TRIMERS = [a + b + c for a in BASES for b in BASES for c in BASES]


def clean_rna(seq):
    return "".join(ch for ch in str(seq).upper().strip().replace("T", "U") if ch in "AUGC")


def rev_comp_rna(seq):
    return seq.translate(str.maketrans("AUGC", "UACG"))[::-1]


def duplex_dg(s):
    return sum(NN_DG.get(s[i : i + 2], -1.8) for i in range(max(0, len(s) - 1)))


def seed_duplex_tm(guide_19):
    """Nearest-neighbor RNA/RNA melting temperature Tm (deg C) of 7-nt seed (pos 2-8, 0-indexed [1:8])
    following Xia et al. (1998) / siDirect 2.0 (Naito et al., 2009) at CT=100 nM, [Na+]=100 mM."""
    seed = guide_19[1:8]
    # Initiation parameters (Xia et al. 1998)
    dH = 3.61
    dS = -1.5
    # Terminal AU penalty
    if seed[0] in "AU":
        dH += 3.72; dS += 10.5
    if seed[-1] in "AU":
        dH += 3.72; dS += 10.5
    for i in range(len(seed) - 1):
        di = seed[i : i + 2]
        dH += NN_DH.get(di, -10.5)
        dS += NN_DS.get(di, -27.0)
    # R = 1.987 cal/(mol*K), CT = 1e-7 M (non-self-complementary: CT/4)
    # Salt correction for 100 mM Na+ relative to 1 M Na+ (standard -16.6 * log10(1.0/0.1) approx -7.2 C or SantaLucia/Owczarzy)
    R = 1.987
    CT = 1e-7
    tm_1M = (1000.0 * dH) / (dS + R * math.log(CT / 4.0)) - 273.15
    # Standard monovalent salt adjustment from 1M to 100mM Na+ (siDirect 2.0 / Ui-Tei 2008: ~ -7.0 C for 7-mer)
    tm_100mM = tm_1M - 7.0
    return round(float(tm_100mM), 2)


def featurize_sirna_df(df):
    feats = []
    for r in df.itertuples():
        s = clean_rna(r.siRNA).ljust(19, "A")[:19]
        oh = [1.0 if ch == b else 0.0 for ch in s for b in BASES]
        di = [s.count(d) / 18.0 for d in DIMERS]
        tri = [s.count(t) / 17.0 for t in TRIMERS]
        dg_all, dg_5p, dg_3p = duplex_dg(s), duplex_dg(s[:5]), duplex_dg(s[14:19])
        ddg_asym = dg_5p - dg_3p
        gc_all = (s.count("G") + s.count("C")) / 19.0
        gc_seed = (s[1:8].count("G") + s[1:8].count("C")) / 7.0
        gc_mid = (s[8:12].count("G") + s[8:12].count("C")) / 4.0
        gc_3p = (s[12:19].count("G") + s[12:19].count("C")) / 7.0
        au_5p = (s[:7].count("A") + s[:7].count("U")) / 7.0
        pos1_au = 1.0 if s[0] in "AU" else 0.0
        pos19_gc = 1.0 if s[18] in "GC" else 0.0
        pos10_au = 1.0 if s[9] in "AU" else 0.0
        has_poly4 = 1.0 if any(b * 4 in s for b in BASES) else 0.0
        mseq = clean_rna(getattr(r, "mRNA", ""))
        mgc = (mseq.count("G") + mseq.count("C")) / max(1, len(mseq))
        feats.append(oh + di + tri + [dg_all, dg_5p, dg_3p, ddg_asym, gc_all, gc_seed, gc_mid, gc_3p, au_5p, pos1_au, pos19_gc, pos10_au, has_poly4, mgc])
    return np.array(feats, dtype=np.float32)


# Train production efficacy ensemble on N=3,535 assays
datasets = {
    "Hu_2431": pd.read_csv(SIRNA_DIR / "OligoFormer_Hu_2431.csv"),
    "MixSet": pd.read_csv(SIRNA_DIR / "OligoFormer_Mix.csv"),
    "Taka": pd.read_csv(SIRNA_DIR / "OligoFormer_Taka.csv"),
}
df_all = pd.concat(list(datasets.values()), ignore_index=True)
X_all = featurize_sirna_df(df_all)
y_all = df_all["label"].values.astype(np.float64)
m_xgb = XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2, verbosity=0).fit(X_all, y_all)
m_lgb = LGBMRegressor(n_estimators=250, num_leaves=20, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2, verbose=-1).fit(X_all, y_all)
m_rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=2).fit(X_all, y_all)
sc_all = StandardScaler().fit(X_all)
m_rdg = Ridge(alpha=50.0).fit(sc_all.transform(X_all), y_all)


def predict_eff(X_cand):
    p = 0.35 * m_xgb.predict(X_cand) + 0.35 * m_lgb.predict(X_cand) + 0.20 * m_rf.predict(X_cand) + 0.10 * m_rdg.predict(sc_all.transform(X_cand))
    return np.clip(p, 0.0, 1.0)


# Fetch/cache canonical cDNA for every prioritized hub + 200 top GTEx normal-lung protein-coding transcripts
luad_hubs = [h["gene"] for h in h2_res["top10_luad_hubs"][:5]]
lusc_hubs = [h["gene"] for h in h2_res["top10_lusc_hubs"][:5]]
target_genes = sorted(set(luad_hubs + lusc_hubs))

gtex_sorted = pd.read_csv(DATA / "gtex_v8_normal_lung_tpm.csv").sort_values("gtex_lung_tpm", ascending=False)
bg_pool = [g for g in gtex_sorted["gene"].head(320).tolist() if not g.startswith("MT-") and not g.startswith("RP") and g not in target_genes][:220]

cache_path = DATA / "ensembl_utrome_200.json"
if cache_path.exists():
    seq_cache = json.load(open(cache_path))
else:
    seq_cache = {}


def fetch_ensembl_cdna(gene_sym):
    if gene_sym in seq_cache and seq_cache[gene_sym]:
        return gene_sym, seq_cache[gene_sym]
    for attempt in range(2):
        try:
            u1 = f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{gene_sym}?expand=1;content-type=application/json"
            req1 = urllib.request.Request(u1, headers={"User-Agent": UA})
            with urllib.request.urlopen(req1, timeout=15) as r:
                info = json.loads(r.read().decode())
            tid = None
            for tr in info.get("Transcript", []):
                if tr.get("is_canonical") == 1:
                    tid = tr["id"]; break
            if not tid and info.get("Transcript"):
                tid = info["Transcript"][0]["id"]
            if not tid:
                return gene_sym, None
            u2 = f"https://rest.ensembl.org/sequence/id/{tid}?type=cdna;content-type=text/plain"
            req2 = urllib.request.Request(u2, headers={"User-Agent": UA})
            with urllib.request.urlopen(req2, timeout=15) as r:
                seq = clean_rna(r.read().decode())
            return gene_sym, {"transcript_id": tid, "seq": seq}
        except Exception:
            time.sleep(0.4)
    return gene_sym, None


to_fetch = [g for g in target_genes + bg_pool if g not in seq_cache]
if to_fetch:
    print(f"  Fetching {len(to_fetch)} canonical cDNAs from Ensembl REST API (parallel)...")
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as ex:
        for g, val in ex.map(fetch_ensembl_cdna, to_fetch):
            if val and len(val["seq"]) >= 200:
                seq_cache[g] = val
    with open(cache_path, "w") as f:
        json.dump(seq_cache, f)

hub_seqs = {g: seq_cache[g] for g in target_genes if g in seq_cache}
# Same silent-shortfall guard as 05_stage6_7_sirna_h3.py. The dict comprehension above
# drops any hub absent from the cache without comment; the per-hub loop further down then
# dies with a bare KeyError hundreds of lines later, and the beta-sweep lines in between
# print means over a short panel while still labelling them for the full one.
_missing_hubs = [g for g in target_genes if g not in hub_seqs]
if _missing_hubs:
    raise SystemExit(
        f"cDNA missing for prioritized hub(s) {_missing_hubs} ({len(hub_seqs)} of "
        f"{len(target_genes)} retrieved): populate {cache_path} with these genes on a "
        "host with access to rest.ensembl.org, then re-run."
    )
bg_seqs = {g: seq_cache[g] for g in bg_pool if g in seq_cache}
# Cap to clean 200 if >200
bg_keys = list(bg_seqs.keys())[:200]
bg_seqs = {g: bg_seqs[g] for g in bg_keys}
total_bg_nt = sum(len(v["seq"]) for v in bg_seqs.values())
print(f"  Loaded {len(hub_seqs)} hub cDNAs & {len(bg_seqs)} real GTEx normal-lung background transcripts ({total_bg_nt:,} nt total)")

# Build 7-mer & 6-mer inverted index weighted by log2(1 + GTEx_TPM)
gtex_map = gtex_sorted.set_index("gene")["gtex_lung_tpm"].to_dict()
seed7_idx = {}
seed6_idx = {}
for g, info in bg_seqs.items():
    s = info["seq"]
    w = math.log2(1.0 + float(gtex_map.get(g, 1.0)))
    seen7 = set(s[i : i + 7] for i in range(len(s) - 6))
    seen6 = set(s[i : i + 6] for i in range(len(s) - 5))
    for k in seen7:
        seed7_idx[k] = seed7_idx.get(k, 0.0) + w
    for k in seen6:
        seed6_idx[k] = seed6_idx.get(k, 0.0) + w

seed7_cnt = {}
for g, info in bg_seqs.items():
    s = info["seq"]
    for k in set(s[i : i + 7] for i in range(len(s) - 6)):
        seed7_cnt[k] = seed7_cnt.get(k, 0) + 1

# Enumerate & score all valid 19-nt siRNA candidates across every prioritized hub
hub_candidates = {}
total_screened = 0
for g, info in hub_seqs.items():
    seq = info["seq"]
    rows = []
    for pos in range(50, len(seq) - 70, 3):
        target_19 = seq[pos : pos + 19]
        guide_19 = rev_comp_rna(target_19)
        gc = (guide_19.count("G") + guide_19.count("C")) / 19.0
        if not (0.30 <= gc <= 0.58):
            continue
        if any(b * 4 in guide_19 for b in BASES):
            continue
        # Immune motif filter (avoid GUCCUUCAA / UGUGU Toll-like receptor 7/8 motifs)
        if "GUCCUUCAA" in guide_19 or "UGUGU" in guide_19:
            continue
        m_win = seq[max(0, pos - 19) : min(len(seq), pos + 38)]
        seed7_rc = rev_comp_rna(guide_19[1:8])
        seed6_rc = rev_comp_rna(guide_19[1:7])
        r_off_raw = seed7_idx.get(seed7_rc, 0.0) + 0.25 * seed6_idx.get(seed6_rc, 0.0)
        hits7 = seed7_cnt.get(seed7_rc, 0)
        tm = seed_duplex_tm(guide_19)
        rows.append({
            "gene": g, "pos": pos, "siRNA": guide_19, "mRNA": m_win,
            "gc": round(gc, 3), "seed_tm_c": tm, "hits_7mer_200bg": hits7, "r_off_raw": r_off_raw,
        })
    cdf = pd.DataFrame(rows)
    total_screened += len(cdf)
    X_c = featurize_sirna_df(cdf)
    cdf["pred_eff"] = predict_eff(X_c)
    # Normalize R_off to [0, 1] per hub via 95th percentile so beta is dimensionless
    p95 = float(np.percentile(cdf["r_off_raw"], 95)) + 1e-6
    cdf["r_off_norm"] = np.clip(cdf["r_off_raw"] / p95, 0.0, 1.5)
    hub_candidates[g] = cdf

# Run 6-point Beta Pareto Frontier Sweep
betas = [0.0, 0.10, 0.20, 0.35, 0.50, 0.75]
frontier_rows = []
for b in betas:
    effs, hits_list, roff_list, tms, tm_safe = [], [], [], [], []
    luad_effs, luad_hits, luad_roff, luad_tms = [], [], [], []
    lusc_effs, lusc_hits, lusc_roff, lusc_tms = [], [], [], []
    for g, cdf in hub_candidates.items():
        # Include gentle Tm safety bonus only in reporting; keep Eq. (4) pure: U = eff - beta * R_off
        u = cdf["pred_eff"] - b * cdf["r_off_norm"]
        top5 = cdf.assign(U=u).sort_values("U", ascending=False).head(5)
        effs.extend(top5["pred_eff"].tolist())
        hits_list.extend(top5["hits_7mer_200bg"].tolist())
        roff_list.extend(top5["r_off_raw"].tolist())
        tms.extend(top5["seed_tm_c"].tolist())
        tm_safe.extend((top5["seed_tm_c"] < 21.5).tolist())
        if g in luad_hubs:
            luad_effs.extend(top5["pred_eff"].tolist()); luad_hits.extend(top5["hits_7mer_200bg"].tolist())
            luad_roff.extend(top5["r_off_raw"].tolist()); luad_tms.extend(top5["seed_tm_c"].tolist())
        if g in lusc_hubs:
            lusc_effs.extend(top5["pred_eff"].tolist()); lusc_hits.extend(top5["hits_7mer_200bg"].tolist())
            lusc_roff.extend(top5["r_off_raw"].tolist()); lusc_tms.extend(top5["seed_tm_c"].tolist())
    row = {
        "beta": b,
        "all_mean_eff": round(float(np.mean(effs)), 4),
        "all_mean_7mer_hits": round(float(np.mean(hits_list)), 2),
        "all_mean_roff_raw": round(float(np.mean(roff_list)), 2),
        "all_mean_seed_tm_c": round(float(np.mean(tms)), 2),
        "all_pct_tm_under_21_5": round(100.0 * float(np.mean(tm_safe)), 1),
        "luad_mean_eff": round(float(np.mean(luad_effs)), 4),
        "luad_mean_7mer_hits": round(float(np.mean(luad_hits)), 2),
        "luad_mean_roff_raw": round(float(np.mean(luad_roff)), 2),
        "luad_mean_seed_tm_c": round(float(np.mean(luad_tms)), 2),
        "lusc_mean_eff": round(float(np.mean(lusc_effs)), 4),
        "lusc_mean_7mer_hits": round(float(np.mean(lusc_hits)), 2),
        "lusc_mean_roff_raw": round(float(np.mean(lusc_roff)), 2),
        "lusc_mean_seed_tm_c": round(float(np.mean(lusc_tms)), 2),
    }
    frontier_rows.append(row)
    print(f"  Beta={b:4.2f} | All{len(target_genes)}: Eff={row['all_mean_eff']:.4f}, 7merHits={row['all_mean_7mer_hits']:5.2f}, Roff={row['all_mean_roff_raw']:6.1f}, SeedTm={row['all_mean_seed_tm_c']:5.2f}C (Tm<21.5C: {row['all_pct_tm_under_21_5']:5.1f}%)")

# Top-1 candidate per hub at beta=0.35 enforcing siDirect 2.0 Tm < 21.5 C safety pre-filter
top1_200bg = []
for g in target_genes:
    cdf = hub_candidates[g]
    cdf_safe = cdf[cdf["seed_tm_c"] < 21.5]
    use_df = cdf_safe if len(cdf_safe) > 0 else cdf
    u = use_df["pred_eff"] - 0.35 * use_df["r_off_norm"]
    best = use_df.assign(U=u).sort_values("U", ascending=False).iloc[0]
    top1_200bg.append({
        "gene": g,
        "transcript_id": hub_seqs[g]["transcript_id"],
        "pos": int(best["pos"]),
        "guide_19nt": best["siRNA"],
        "pred_eff": round(float(best["pred_eff"]), 4),
        "gc": float(best["gc"]),
        "seed_tm_c": float(best["seed_tm_c"]),
        "tm_safe_lt_21_5": bool(best["seed_tm_c"] < 21.5),
        "hits_7mer_200bg": int(best["hits_7mer_200bg"]),
        "r_off_raw": round(float(best["r_off_raw"]), 2),
    })

exp_c = {
    "n_bg_transcripts": len(bg_seqs),
    "total_bg_nt": total_bg_nt,
    "total_screened_candidates": total_screened,
    "beta_frontier": frontier_rows,
    "top1_per_hub_beta035_200bg": top1_200bg,
}
with open(RES / "expansion_stage7_utrome_tm.json", "w") as f:
    json.dump(exp_c, f, indent=2)


# Taka 3-Fold Random CV matched control (matching 3-fold GroupKFold training size)
df_taka = datasets["Taka"]
X_taka = featurize_sirna_df(df_taka)
y_taka = df_taka["label"].values.astype(np.float64)
yb_taka = df_taka["y"].values.astype(int)
kf3 = KFold(n_splits=3, shuffle=True, random_state=42)
oof_taka = {m: np.zeros(len(y_taka)) for m in ["XGBoost", "LightGBM", "RandomForest", "Ridge"]}
for tr, te in kf3.split(X_taka, y_taka):
    sc_t = StandardScaler().fit(X_taka[tr])
    oof_taka["XGBoost"][te] = XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2, verbosity=0).fit(X_taka[tr], y_taka[tr]).predict(X_taka[te])
    oof_taka["LightGBM"][te] = LGBMRegressor(n_estimators=200, num_leaves=20, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2, verbose=-1).fit(X_taka[tr], y_taka[tr]).predict(X_taka[te])
    oof_taka["RandomForest"][te] = RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=2).fit(X_taka[tr], y_taka[tr]).predict(X_taka[te])
    oof_taka["Ridge"][te] = Ridge(alpha=50.0).fit(sc_t.transform(X_taka[tr]), y_taka[tr]).predict(sc_t.transform(X_taka[te]))
ens_taka3 = 0.35 * oof_taka["XGBoost"] + 0.35 * oof_taka["LightGBM"] + 0.20 * oof_taka["RandomForest"] + 0.10 * oof_taka["Ridge"]
exp_c["taka_3fold_random_ctrl"] = {
    "pcc": round(float(stats.pearsonr(y_taka, ens_taka3)[0]), 4),
    "spcc": round(float(stats.spearmanr(y_taka, ens_taka3)[0]), 4),
    "auroc": round(float(roc_auc_score(yb_taka, ens_taka3)), 4),
}
with open(RES / "expansion_stage7_utrome_tm.json", "w") as f:
    json.dump(exp_c, f, indent=2)
print(f"  Taka 3-Fold Random CV control: PCC={exp_c['taka_3fold_random_ctrl']['pcc']:.4f}, AUROC={exp_c['taka_3fold_random_ctrl']['auroc']:.4f}")

print(f"\nALL 3 EXPANSIONS COMPLETED CLEANLY IN {time.time() - t0:.1f}s!")
