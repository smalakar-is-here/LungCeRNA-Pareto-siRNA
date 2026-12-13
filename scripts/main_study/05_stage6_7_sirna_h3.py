import concurrent.futures
import json
import pathlib
import time
import urllib.request
import warnings

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import GroupKFold, KFold
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

UA = "LungCeRNA-Pareto-siRNA/1.0 (+https://github.com/smalakar-is-here/LungCeRNA-Pareto-siRNA)"
ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
RES = ROOT / "results"
SIRNA_DIR = DATA / "project_data/04_sirna_benchmarks"

t0 = time.time()
print("=== STAGE 6-7: LEAKAGE-FREE siRNA EFFICACY & LUNG OFF-TARGET DESIGN (H3) ===")

# Nearest-neighbor RNA/RNA duplex free energy (kcal/mol, Xia et al. / Turner 37C)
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
    s = str(seq).upper().strip().replace("T", "U")
    s = "".join(ch for ch in s if ch in "AUGC")
    return s


def rev_comp_rna(seq):
    tr = str.maketrans("AUGC", "UACG")
    return seq.translate(tr)[::-1]


def duplex_dg(s):
    return sum(NN_DG.get(s[i : i + 2], -1.8) for i in range(max(0, len(s) - 1)))


def featurize_sirna_df(df):
    feats = []
    for r in df.itertuples():
        s = clean_rna(r.siRNA)
        if len(s) < 19:
            s = s.ljust(19, "A")
        s19 = s[:19]
        # 1. Position-specific one-hot (19 * 4 = 76)
        oh = []
        for ch in s19:
            oh.extend([1.0 if ch == b else 0.0 for b in BASES])
        # 2. Dinucleotide freqs (16)
        di = [s19.count(d) / 18.0 for d in DIMERS]
        # 3. Trinucleotide freqs (64)
        tri = [s19.count(t) / 17.0 for t in TRIMERS]
        # 4. Thermodynamics & regional GC (14)
        dg_all = duplex_dg(s19)
        dg_5p = duplex_dg(s19[:5])
        dg_3p = duplex_dg(s19[14:19])
        ddg_asym = dg_5p - dg_3p  # positive => less stable 5' end (favorable guide loading!)
        gc_all = (s19.count("G") + s19.count("C")) / 19.0
        gc_seed = (s19[1:8].count("G") + s19[1:8].count("C")) / 7.0
        gc_mid = (s19[8:12].count("G") + s19[8:12].count("C")) / 4.0
        gc_3p = (s19[12:19].count("G") + s19[12:19].count("C")) / 7.0
        au_5p = (s19[:7].count("A") + s19[:7].count("U")) / 7.0
        pos1_au = 1.0 if s19[0] in "AU" else 0.0
        pos19_gc = 1.0 if s19[18] in "GC" else 0.0
        pos10_au = 1.0 if s19[9] in "AU" else 0.0
        has_poly4 = 1.0 if any(b * 4 in s19 for b in BASES) else 0.0
        # Target mRNA local GC
        mseq = clean_rna(getattr(r, "mRNA", ""))
        mgc = (mseq.count("G") + mseq.count("C")) / max(1, len(mseq))
        bio = [dg_all, dg_5p, dg_3p, ddg_asym, gc_all, gc_seed, gc_mid, gc_3p, au_5p, pos1_au, pos19_gc, pos10_au, has_poly4, mgc]
        feats.append(oh + di + tri + bio)
    return np.array(feats, dtype=np.float32)


def assign_mrna_groups(df):
    """Cluster siRNAs targeting overlapping mRNA loci (connected components sharing any 15-mer in their 57-nt mRNA window)."""
    mseqs = [clean_rna(x) for x in df["mRNA"].fillna("")]
    n = len(mseqs)
    parent = list(range(n))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra
    kmer_first = {}
    for i, seq in enumerate(mseqs):
        for j in range(0, max(0, len(seq) - 14), 3):
            km = seq[j : j + 15]
            if km in kmer_first:
                union(i, kmer_first[km])
            else:
                kmer_first[km] = i
    roots = [find(i) for i in range(n)]
    uniq = {r: idx for idx, r in enumerate(sorted(set(roots)))}
    groups = np.array([uniq[r] for r in roots], dtype=int)
    med_len = float(np.median([len(x) for x in mseqs])) if mseqs else 0.0
    return groups, len(uniq), med_len


# 1. Benchmark Random vs Target-mRNA Grouped 5-Fold CV across Hu_2431, MixSet, Taka
datasets = {
    "Hu_2431": pd.read_csv(SIRNA_DIR / "OligoFormer_Hu_2431.csv"),
    "MixSet": pd.read_csv(SIRNA_DIR / "OligoFormer_Mix.csv"),
    "Taka": pd.read_csv(SIRNA_DIR / "OligoFormer_Taka.csv"),
}

bench_rows = []
for dname, df in datasets.items():
    X = featurize_sirna_df(df)
    y = df["label"].values.astype(np.float64)
    y_bin = df["y"].values.astype(int)
    groups, n_grp, med_mlen = assign_mrna_groups(df)
    print(f"\nDataset {dname}: n={len(df)}, unique target-mRNA groups={n_grp} (median mRNA len={med_mlen:.0f} nt)")

    models = {
        "Ridge": lambda: Ridge(alpha=50.0),
        "RandomForest": lambda: RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=2),
        "XGBoost": lambda: XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2, verbosity=0),
        "LightGBM": lambda: LGBMRegressor(n_estimators=200, num_leaves=20, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2, verbose=-1),
    }

    for split_name, splitter in [
        ("Random 5-Fold CV", KFold(n_splits=5, shuffle=True, random_state=42)),
        ("Target-mRNA Grouped CV", GroupKFold(n_splits=min(5, n_grp))),
    ]:
        # Run each model + ensemble
        oof_dict = {}
        for mname, mfn in models.items():
            oof = np.zeros(len(y), dtype=np.float64)
            splits = splitter.split(X, y, groups) if "Grouped" in split_name else splitter.split(X, y)
            for tr, te in splits:
                sc = StandardScaler()
                X_tr = sc.fit_transform(X[tr]) if mname == "Ridge" else X[tr]
                X_te = sc.transform(X[te]) if mname == "Ridge" else X[te]
                mdl = mfn()
                mdl.fit(X_tr, y[tr])
                oof[te] = mdl.predict(X_te)
            oof_dict[mname] = oof
            pcc = float(stats.pearsonr(y, oof)[0])
            spcc = float(stats.spearmanr(y, oof)[0])
            auc = float(roc_auc_score(y_bin, oof)) if len(set(y_bin)) > 1 else 0.5
            rmse = float(np.sqrt(mean_squared_error(y, oof)))
            bench_rows.append({
                "dataset": dname, "n": len(df), "n_groups": n_grp,
                "split": split_name, "model": mname,
                "pcc": round(pcc, 4), "spcc": round(spcc, 4), "auroc": round(auc, 4), "rmse": round(rmse, 4),
            })
        # Blended Ensemble (XGB + LGBM + RF + Ridge)
        ens_oof = 0.35 * oof_dict["XGBoost"] + 0.35 * oof_dict["LightGBM"] + 0.20 * oof_dict["RandomForest"] + 0.10 * oof_dict["Ridge"]
        pcc = float(stats.pearsonr(y, ens_oof)[0])
        spcc = float(stats.spearmanr(y, ens_oof)[0])
        auc = float(roc_auc_score(y_bin, ens_oof)) if len(set(y_bin)) > 1 else 0.5
        rmse = float(np.sqrt(mean_squared_error(y, ens_oof)))
        bench_rows.append({
            "dataset": dname, "n": len(df), "n_groups": n_grp,
            "split": split_name, "model": "Ensemble (XGB+LGBM+RF+Ridge)",
            "pcc": round(pcc, 4), "spcc": round(spcc, 4), "auroc": round(auc, 4), "rmse": round(rmse, 4),
        })
        print(f"  [{dname:7s}] {split_name:24s} | Ensemble: PCC={pcc:.4f}, SPCC={spcc:.4f}, AUROC={auc:.4f}, RMSE={rmse:.4f}")


# Cross-dataset zero-shot generalization (disjoint laboratories & target mRNAs)
X_hu = featurize_sirna_df(datasets["Hu_2431"])
y_hu = datasets["Hu_2431"]["label"].values.astype(np.float64)
sc_hu = StandardScaler().fit(X_hu)
hu_models = [
    XGBRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2, verbosity=0).fit(X_hu, y_hu),
    LGBMRegressor(n_estimators=200, num_leaves=20, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2, verbose=-1).fit(X_hu, y_hu),
    RandomForestRegressor(n_estimators=150, max_depth=12, random_state=42, n_jobs=2).fit(X_hu, y_hu),
    Ridge(alpha=50.0).fit(sc_hu.transform(X_hu), y_hu),
]
for tname in ["MixSet", "Taka"]:
    Xt = featurize_sirna_df(datasets[tname])
    yt = datasets[tname]["label"].values.astype(np.float64)
    yt_b = datasets[tname]["y"].values.astype(int)
    pt = 0.35 * hu_models[0].predict(Xt) + 0.35 * hu_models[1].predict(Xt) + 0.20 * hu_models[2].predict(Xt) + 0.10 * hu_models[3].predict(sc_hu.transform(Xt))
    pcc = float(stats.pearsonr(yt, pt)[0])
    spcc = float(stats.spearmanr(yt, pt)[0])
    auc = float(roc_auc_score(yt_b, pt))
    rmse = float(np.sqrt(mean_squared_error(yt, pt)))
    bench_rows.append({
        "dataset": f"Hu_2431 -> {tname}", "n": len(yt), "n_groups": 0,
        "split": "Cross-Dataset Zero-Shot", "model": "Ensemble (XGB+LGBM+RF+Ridge)",
        "pcc": round(pcc, 4), "spcc": round(spcc, 4), "auroc": round(auc, 4), "rmse": round(rmse, 4),
    })
    print(f"  [Hu->{tname:6s}] Cross-Dataset Zero-Shot | Ensemble: PCC={pcc:.4f}, SPCC={spcc:.4f}, AUROC={auc:.4f}, RMSE={rmse:.4f}")

# 2. Train Final Production Efficacy Ensemble on combined Hu_2431 + MixSet + Taka (n=3,535)
df_all = pd.concat(list(datasets.values()), ignore_index=True)
X_all = featurize_sirna_df(df_all)
y_all = df_all["label"].values.astype(np.float64)
print(f"\nTraining final siRNA efficacy ensemble on N={len(df_all):,} verified assays...")
m_xgb = XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2, verbosity=0).fit(X_all, y_all)
m_lgb = LGBMRegressor(n_estimators=250, num_leaves=20, learning_rate=0.05, subsample=0.8, colsample_bytree=0.7, random_state=42, n_jobs=2, verbose=-1).fit(X_all, y_all)
m_rf = RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42, n_jobs=2).fit(X_all, y_all)
sc_all = StandardScaler().fit(X_all)
m_rdg = Ridge(alpha=50.0).fit(sc_all.transform(X_all), y_all)


def predict_eff(X_cand):
    p = (
        0.35 * m_xgb.predict(X_cand)
        + 0.35 * m_lgb.predict(X_cand)
        + 0.20 * m_rf.predict(X_cand)
        + 0.10 * m_rdg.predict(sc_all.transform(X_cand))
    )
    return np.clip(p, 0.0, 1.0)


# 3. Fetch REAL Human cDNA Sequences from Ensembl REST API for Top Pareto LUAD & LUSC Hubs + Background Lung 3'-UTRs
h2_res = json.load(open(RES / "stage4_5_h2_results.json"))
luad_hubs = [h["gene"] for h in h2_res["top10_luad_hubs"][:5]]
lusc_hubs = [h["gene"] for h in h2_res["top10_lusc_hubs"][:5]]
target_genes = sorted(set(luad_hubs + lusc_hubs))
print(f"\nFetching real human canonical cDNA sequences from Ensembl REST API for {len(target_genes)} hubs: {target_genes}")

# Also fetch 40 highly-expressed GTEx v8 normal-lung transcripts as real lung off-target 3'-UTR background!
gtex = pd.read_csv(DATA / "gtex_v8_normal_lung_tpm.csv").sort_values("gtex_lung_tpm", ascending=False)
bg_genes = [g for g in gtex["gene"].head(80).tolist() if not g.startswith("MT-") and g not in target_genes][:40]


# Sequences come from the cache when it holds them, so a host without outbound
# network can still run this stage. The cache is the same file stage 08 uses, built by
# scripts in 04_experiments/reproducibility_campaign_uiu/scripts/populate_ensembl_cache.py.
SEQ_CACHE_PATH = DATA / "ensembl_utrome_200.json"
seq_cache = {}
if SEQ_CACHE_PATH.exists():
    try:
        seq_cache = json.loads(SEQ_CACHE_PATH.read_text())
        print(f"  cDNA cache: {len(seq_cache)} entries from {SEQ_CACHE_PATH.name}")
    except Exception as exc:
        print(f"  cDNA cache unreadable ({exc}); falling back to the API")


def fetch_ensembl_cdna(gene_sym):
    hit = seq_cache.get(gene_sym)
    if hit and hit.get("seq"):
        return gene_sym, hit.get("transcript_id"), clean_rna(hit["seq"])
    try:
        u1 = f"https://rest.ensembl.org/lookup/symbol/homo_sapiens/{gene_sym}?expand=1;content-type=application/json"
        req1 = urllib.request.Request(u1, headers={"User-Agent": UA})
        with urllib.request.urlopen(req1, timeout=20) as r:
            info = json.loads(r.read().decode())
        canon = info.get("canonical_transcript", "").split(".")[0]
        if not canon:
            trs = info.get("Transcript") or []
            canon = trs[0]["id"] if trs else ""
        if not canon:
            return gene_sym, None, None
        u2 = f"https://rest.ensembl.org/sequence/id/{canon}?type=cdna;content-type=application/json"
        req2 = urllib.request.Request(u2, headers={"User-Agent": UA})
        with urllib.request.urlopen(req2, timeout=20) as r:
            seq = json.loads(r.read().decode()).get("seq", "")
        return gene_sym, canon, clean_rna(seq)
    except Exception:
        return gene_sym, None, None


hub_seqs = {}
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
    for g, tid, seq in ex.map(fetch_ensembl_cdna, target_genes):
        if seq and len(seq) >= 100:
            hub_seqs[g] = (tid, seq)
            print(f"  [HUB] {g:10s} ({tid}): {len(seq):,} nt")

bg_seqs = []
with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
    for g, tid, seq in ex.map(fetch_ensembl_cdna, bg_genes):
        if seq and len(seq) >= 150:
            bg_seqs.append((g, seq))
print(f"Loaded {len(bg_seqs)} highly-expressed GTEx normal-lung background transcripts ({sum(len(s) for _, s in bg_seqs):,} nt total).")

# Fail here rather than later. fetch_ensembl_cdna returns None on any error, including a
# total network failure, so an unreachable Ensembl is indistinguishable from a gene with
# no sequence. Without a background pool every off-target count divides by zero and the
# H3 ablation reports nan, which then reaches the manuscript macros as "nan\%" and reads
# as a result rather than a failed run. This stage produced exactly that before the cache
# existed, on a host with no outbound network.
if not hub_seqs:
    raise SystemExit(
        f"no hub cDNA available for {target_genes}: populate {SEQ_CACHE_PATH} or give "
        "this host access to rest.ensembl.org"
    )
# Every prioritized hub must have a sequence, not merely some of them. `if not hub_seqs`
# above only catches a total failure; a single hub missing from the cache on an air-gapped
# host used to pass silently, and this stage then wrote a design table covering fewer hubs
# than Stage 5 prioritized. That happened for real: when the LUSC panel changed to include
# WNK3, which was absent from the cache, this stage reported 6 designed hubs out of 7
# without any error, and the shortfall only surfaced downstream as a KeyError in
# 08_run_expansions.py. A short panel silently changes every per-hub mean in the H3
# ablation and every "N/N hubs" count in the manuscript, so fail here instead.
_missing_hubs = [g for g in target_genes if g not in hub_seqs]
if _missing_hubs:
    raise SystemExit(
        f"cDNA missing for prioritized hub(s) {_missing_hubs} ({len(hub_seqs)} of "
        f"{len(target_genes)} retrieved); designing siRNAs for a subset would silently "
        f"shrink the H3 panel. Populate {SEQ_CACHE_PATH} with these genes on a host with "
        "access to rest.ensembl.org, then re-run."
    )
if len(bg_seqs) < 10:
    raise SystemExit(
        f"only {len(bg_seqs)} of {len(bg_genes)} normal-lung background transcripts "
        f"available, which is too few for off-target scoring; populate {SEQ_CACHE_PATH} "
        "or give this host access to rest.ensembl.org"
    )

# Pre-index all 7mer, 8mer, and 14mer occurrences across normal-lung background transcripts for exact seed & alignment off-target scoring!
from collections import Counter
bg_7mer = Counter()
bg_8mer = Counter()
bg_14mer = Counter()
for _, seq in bg_seqs:
    # Approximate 3'-UTR as terminal 40% of cDNA (or last 1500 nt) for seed off-target enrichment
    utr = seq[-min(1500, max(200, int(len(seq) * 0.4))):]
    for i in range(len(utr) - 6):
        bg_7mer[utr[i : i + 7]] += 1
    for i in range(len(utr) - 7):
        bg_8mer[utr[i : i + 8]] += 1
    for i in range(len(seq) - 13):
        bg_14mer[seq[i : i + 14]] += 1

# 4. Stage 7 Candidate Enumeration & Joint Efficacy vs. Lung Off-Target Optimization (Eq. 4) — Testing H3
print("\n=== STAGE 7: CANDIDATE siRNA DESIGN & H3 OFF-TARGET ABLATION ===")
design_rows = []
h3_ablation = []

for sub_name, hub_list in [("LUAD", luad_hubs), ("LUSC", lusc_hubs)]:
    eff_only_e, eff_only_seed, eff_only_off = [], [], []
    pareto_e, pareto_seed, pareto_off = [], [], []

    for g in hub_list:
        if g not in hub_seqs:
            continue
        tid, cdna = hub_seqs[g]
        # Slide 19-nt window across target mRNA (step=3 nt for dense coverage while fast)
        cands = []
        for pos in range(50, len(cdna) - 70, 3):
            target_19 = cdna[pos : pos + 19]
            if len(target_19) != 19:
                continue
            guide = rev_comp_rna(target_19)  # 5'->3' antisense guide strand
            gc = (guide.count("G") + guide.count("C")) / 19.0
            # Basic biophysical viability filter: 30% <= GC <= 60%, no 4-mer homopolymers, no immune motifs
            if not (0.30 <= gc <= 0.60):
                continue
            if any(b * 4 in guide for b in BASES):
                continue
            if "UGUGU" in guide or "GUCCUUCAA" in guide:
                continue
            flank = cdna[max(0, pos - 20) : min(len(cdna), pos + 39)]
            # Seed region (guide nt 2-8 -> 7mer-m8 target match is revcomp of guide[1:8])
            seed7_target = rev_comp_rna(guide[1:8])
            seed8_target = seed7_target + "A"  # 8mer canonical site (pos 2-8 + A at pos 1)
            hits_7 = bg_7mer.get(seed7_target, 0)
            hits_8 = bg_8mer.get(seed8_target, 0)
            # Near-match transcriptome alignment burden (14-mer core nt 3-16)
            core14_target = rev_comp_rna(guide[2:16])
            hits_14 = bg_14mer.get(core14_target, 0)
            cands.append((pos, guide, target_19, flank, gc, hits_7, hits_8, hits_14))

        if not cands:
            continue
        cdf = pd.DataFrame(cands, columns=["pos", "siRNA", "target_19", "mRNA", "gc", "hits_7mer", "hits_8mer", "hits_14mer"])
        Xc = featurize_sirna_df(cdf)
        cdf["pred_eff"] = predict_eff(Xc)

        # Normalize Z_seed and A_align to [0, 1] per gene candidate pool (Eq. 4)
        raw_seed = cdf["hits_7mer"] + 2.0 * cdf["hits_8mer"]
        z_seed = (raw_seed - raw_seed.min()) / max(1e-8, float(raw_seed.max() - raw_seed.min()))
        a_align = (cdf["hits_14mer"] - cdf["hits_14mer"].min()) / max(1e-8, float(cdf["hits_14mer"].max() - cdf["hits_14mer"].min()))
        cdf["R_off"] = 0.6 * z_seed + 0.4 * a_align
        beta = 0.35
        cdf["U_pareto"] = cdf["pred_eff"] - beta * cdf["R_off"]

        # Compare Efficacy-Only (beta=0) vs Proposed Pareto Eq. 4 (beta=0.35)
        best_eff = cdf.sort_values("pred_eff", ascending=False).iloc[0]
        best_par = cdf.sort_values("U_pareto", ascending=False).iloc[0]

        eff_only_e.append(float(best_eff["pred_eff"]))
        eff_only_seed.append(float(best_eff["hits_7mer"]))
        eff_only_off.append(float(best_eff["R_off"]))

        pareto_e.append(float(best_par["pred_eff"]))
        pareto_seed.append(float(best_par["hits_7mer"]))
        pareto_off.append(float(best_par["R_off"]))

        design_rows.append({
            "subtype": sub_name,
            "gene": g,
            "ensembl_transcript": tid,
            "n_candidates_screened": int(len(cdf)),
            "guide_5to3": best_par["siRNA"],
            "target_pos_nt": int(best_par["pos"]),
            "gc_pct": round(float(best_par["gc"]) * 100, 1),
            "pred_efficacy": round(float(best_par["pred_eff"]), 4),
            "lung_7mer_offtargets": int(best_par["hits_7mer"]),
            "lung_8mer_offtargets": int(best_par["hits_8mer"]),
            "R_off_norm": round(float(best_par["R_off"]), 4),
            "U_pareto": round(float(best_par["U_pareto"]), 4),
            "eff_only_efficacy": round(float(best_eff["pred_eff"]), 4),
            "eff_only_7mer_offtargets": int(best_eff["hits_7mer"]),
        })
        print(f"  [{sub_name}] {g:8s} ({tid}, {len(cdf):3d} cands) | Pareto Guide: 5'-{best_par['siRNA']}-3' | Eff={best_par['pred_eff']:.3f} (vs {best_eff['pred_eff']:.3f}) | 7mer Off-Targets={int(best_par['hits_7mer'])} (vs {int(best_eff['hits_7mer'])})")

    seed_red = (1.0 - np.mean(pareto_seed) / max(1e-8, np.mean(eff_only_seed))) * 100.0
    roff_red = (1.0 - np.mean(pareto_off) / max(1e-8, np.mean(eff_only_off))) * 100.0
    eff_delta = (np.mean(pareto_e) - np.mean(eff_only_e)) * 100.0
    h3_ablation.append({
        "subtype": sub_name,
        "eff_only_mean_eff": round(float(np.mean(eff_only_e)), 4),
        "pareto_mean_eff": round(float(np.mean(pareto_e)), 4),
        "eff_delta_pct_pts": round(float(eff_delta), 2),
        "eff_only_mean_7mer": round(float(np.mean(eff_only_seed)), 2),
        "pareto_mean_7mer": round(float(np.mean(pareto_seed)), 2),
        "seed_7mer_reduction_pct": round(float(seed_red), 1),
        "roff_reduction_pct": round(float(roff_red), 1),
    })
    print(f"  >> [{sub_name} H3 SUMMARY] 7mer Lung Off-Target Reduction = -{seed_red:.1f}% | R_off Reduction = -{roff_red:.1f}% | Efficacy Delta = {eff_delta:+.2f} pp")

out_h3 = {
    "sirna_benchmarks": bench_rows,
    "h3_offtarget_ablation": h3_ablation,
    "top_designed_sirnas": design_rows,
    "n_bg_lung_transcripts": len(bg_seqs),
}
with open(RES / "stage6_7_h3_results.json", "w") as f:
    json.dump(out_h3, f, indent=2)
print(f"\nStage 6-7 complete in {time.time()-t0:.1f}s -> results/stage6_7_h3_results.json")
