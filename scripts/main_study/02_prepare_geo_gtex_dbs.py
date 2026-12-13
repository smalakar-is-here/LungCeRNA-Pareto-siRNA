import gzip
import json
import os
import pathlib
import re

import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
PROJ = DATA / "project_data"
PROJ_EXT = DATA / "project_data_extended"

# 1. Build GPL570 probe -> Gene Symbol map
print("1. Parsing GPL570 probe annotation...")
probe_to_gene = {}
with gzip.open(DATA / "GPL570_annot.tsv.gz", "rt", errors="ignore") as f:
    in_table = False
    sym_idx = None
    for ln in f:
        if ln.startswith("!platform_table_begin"):
            in_table = True
            header = f.readline().strip().split("\t")
            for i, col in enumerate(header):
                if col.lower() == "gene symbol":
                    sym_idx = i
                    break
            continue
        if ln.startswith("!platform_table_end"):
            break
        if in_table and sym_idx is not None:
            cols = ln.rstrip("\n").split("\t")
            if len(cols) > sym_idx:
                sym = cols[sym_idx].strip()
                if sym and sym != "---":
                    # Take primary gene symbol if multiple separated by ///
                    probe_to_gene[cols[0].strip()] = sym.split("///")[0].strip()
print(f"   GPL570 mapped probes: {len(probe_to_gene):,}")


def parse_geo_series_matrix(gz_path, name):
    print(f"2. Parsing GEO {name}...")
    sample_ids = []
    char_rows = []
    titles = []
    expr_rows = []
    in_mat = False
    header = None
    with gzip.open(gz_path, "rt", errors="ignore") as f:
        for ln in f:
            if ln.startswith("!Sample_geo_accession"):
                sample_ids = [x.strip('"') for x in ln.strip().split("\t")[1:]]
            elif ln.startswith("!Sample_title"):
                titles = [x.strip('"') for x in ln.strip().split("\t")[1:]]
            elif ln.startswith("!Sample_characteristics_ch1"):
                char_rows.append([x.strip('"') for x in ln.strip().split("\t")[1:]])
            elif ln.startswith("!series_matrix_table_begin"):
                in_mat = True
                header = [x.strip('"') for x in f.readline().strip().split("\t")]
                continue
            elif ln.startswith("!series_matrix_table_end"):
                break
            elif in_mat:
                cols = ln.rstrip("\n").split("\t")
                pid = cols[0].strip('"')
                if pid in probe_to_gene:
                    vals = [float(x) if x not in ("", "null", "NA", "NaN") else np.nan for x in cols[1:]]
                    expr_rows.append((probe_to_gene[pid], vals))
    # Build metadata DataFrame per sample by keying each cell on its own "key: value".
    # GEO series-matrix characteristics rows are not guaranteed to be aligned across
    # samples (e.g., GSE31210 places different fields at the same row index across
    # tumor and normal samples). Keying per cell ensures each value lands under its
    # own field name and absent fields remain missing rather than inheriting a
    # neighbour's value.
    col_order = ["sample_id"]
    has_titles = bool(titles and len(titles) == len(sample_ids))
    if has_titles:
        col_order.append("title")

    records = []
    for si, sid in enumerate(sample_ids):
        rec = {"sample_id": sid}
        if has_titles:
            rec["title"] = titles[si]
        key_counts = {}
        for ci, crow in enumerate(char_rows):
            if si >= len(crow):
                continue
            cell = crow[si].strip()
            if not cell:
                continue
            if ":" in cell:
                raw_k, raw_v = cell.split(":", 1)
                base_k = raw_k.strip().lower().replace(" ", "_")
                val = raw_v.strip()
            else:
                base_k = f"char_{ci}"
                val = cell
            cnt = key_counts.get(base_k, 0) + 1
            key_counts[base_k] = cnt
            col = base_k if cnt == 1 else f"{base_k}_{cnt}"
            rec[col] = val
            if col not in col_order:
                col_order.append(col)
        records.append(rec)

    meta = pd.DataFrame(records).reindex(columns=col_order)
    # Build gene-level expression matrix (keep probe with highest variance per gene)
    genes = [r[0] for r in expr_rows]
    mat = np.array([r[1] for r in expr_rows], dtype=np.float32)
    df = pd.DataFrame(mat, columns=header[1:])
    df.insert(0, "gene", genes)
    df["_var"] = np.nanvar(mat, axis=1)
    df = df.sort_values("_var", ascending=False).drop_duplicates("gene").drop(columns=["_var"]).set_index("gene")
    # Log2 transform if max value > 50 (raw MAS5 intensities like GSE31210)
    mx = np.nanmax(df.values)
    if mx > 50:
        df = np.log2(np.clip(df, 1.0, None))
        print(f"   {name}: applied log2(max(x,1)) transform (raw max={mx:.1f})")
    df.to_parquet(DATA / f"{name}_expr.parquet")
    meta.to_csv(DATA / f"{name}_meta.csv", index=False)
    # Print every column, with the count. This line used to truncate at 12, which is
    # how the misaligned GSE31210 characteristics parse stayed invisible: the survival
    # columns sat at positions 17 and 18 and never reached the log, so a run that
    # produced 2 events out of 226 looked no different from a healthy one.
    print(f"   {name}: expr={df.shape}, {len(meta.columns)} meta_cols={list(meta.columns)}")


parse_geo_series_matrix(DATA / "GSE31210_series_matrix.txt.gz", "GSE31210")
parse_geo_series_matrix(DATA / "GSE30219_series_matrix.txt.gz", "GSE30219")
parse_geo_series_matrix(PROJ_EXT / "02_geo_cohorts/GSE19188_series_matrix.txt.gz", "GSE19188")

# 3. Parse GTEx v8 Normal Lung median TPM
print("3. Parsing GTEx v8 Normal Lung median TPM...")
gtex = pd.read_csv(DATA / "GTEx_Analysis_2017-06-05_v8_RNASeQCv1.1.9_gene_median_tpm.gct.gz", sep="\t", skiprows=2)
lung_col = [c for c in gtex.columns if c.strip().lower() == "lung"][0]
gtex_lung = gtex[["Description", lung_col]].rename(columns={"Description": "gene", lung_col: "gtex_lung_tpm"})
gtex_lung = gtex_lung.groupby("gene", as_index=False)["gtex_lung_tpm"].max()
gtex_lung.to_csv(DATA / "gtex_v8_normal_lung_tpm.csv", index=False)
print(f"   GTEx v8 normal lung genes: {len(gtex_lung):,} (median TPM > 1: {(gtex_lung['gtex_lung_tpm'] > 1).sum():,})")

# 4. Build RefSeq NM_* -> HGNC Gene Symbol map and clean miRDB v6 + ENCORI interaction tables
print("4. Mapping miRDB v6 RefSeq targets to HGNC gene symbols...")
hgnc = pd.read_csv(PROJ / "05_gene_annotations/hgnc_human_mrna_lncrna_mirna_annotations.tsv", sep="\t", low_memory=False)
refseq_col = [c for c in hgnc.columns if "refseq" in c.lower()]
sym_col = [c for c in hgnc.columns if c.lower() == "symbol"][0]
print(f"   HGNC columns matching refseq: {refseq_col}, symbol={sym_col}")
refseq_to_sym = {}
if refseq_col:
    rc = refseq_col[0]
    for sym, rstr in zip(hgnc[sym_col].fillna(""), hgnc[rc].fillna("")):
        if not sym or not rstr:
            continue
        for tok in re.split(r"[|,;\s]+", str(rstr)):
            tok = tok.split(".")[0].strip()
            if tok.startswith("NM_") or tok.startswith("NR_"):
                refseq_to_sym[tok] = sym
print(f"   Mapped RefSeq accessions from HGNC: {len(refseq_to_sym):,}")

mirdb = pd.read_csv(PROJ_EXT / "03_cerna_interaction_dbs/miRDB_v6_human_score85plus.tsv.gz", sep="\t")
mirdb["refseq_base"] = mirdb["refseq_target"].str.split(".").str[0]
mirdb["gene_symbol"] = mirdb["refseq_base"].map(refseq_to_sym)
mirdb_mapped = mirdb.dropna(subset=["gene_symbol"]).copy()
# Normalize miRNA precursor/mature names (e.g. hsa-miR-21-5p -> hsa-mir-21 for TCGA miRNA matching AND keep mature)
mirdb_mapped["mirna_precursor"] = mirdb_mapped["mirna_id"].str.lower().str.replace(r"-(3p|5p)$", "", regex=True)
mirdb_agg = mirdb_mapped.groupby(["mirna_id", "mirna_precursor", "gene_symbol"], as_index=False).agg(
    mirdb_score=("prediction_score", "max"),
    mre_count=("refseq_target", "count"),
)
mirdb_agg.to_parquet(DATA / "mirdb_v6_mapped.parquet", index=False)
print(f"   miRDB v6 mapped pairs (score>=85): {len(mirdb_agg):,} ({mirdb_agg['mirna_id'].nunique()} miRNAs, {mirdb_agg['gene_symbol'].nunique()} mRNAs)")

# Which ENCORI table to build from. The default is the export that shipped with the
# project, an 11-lncRNA selection; ENCORI_TABLE points the stage at another file, such
# as the full 1,406-lncRNA table, without disturbing the default run.
ENCORI_PATH = pathlib.Path(
    os.environ.get(
        "ENCORI_TABLE",
        PROJ_EXT / "03_cerna_interaction_dbs/encori_starbase_lung_lncrna_mirna_clip.tsv",
    )
)
print(f"   ENCORI source: {ENCORI_PATH}")

# A direct API response opens with a '#' citation block; the shipped export does not.
# Counted rather than passed as comment="#" so a '#' inside a field cannot truncate a row.
with open(ENCORI_PATH, encoding="utf-8", errors="replace") as fh:
    encori_skip = 0
    for line in fh:
        if not line.startswith("#"):
            break
        encori_skip += 1

# The shipped export carries a trailing tab, so each data row holds one more field than
# the header. Pandas then promotes the first column to the index and every column name
# lands on the wrong data: geneName picks up geneType ("lncRNA" for every row) and the
# real symbols sit in geneID. index_col=False keeps the header aligned with the data.
# Without it this table silently collapses to a single bogus gene and the downstream
# ceRNA candidate set comes out empty.
encori = pd.read_csv(
    ENCORI_PATH,
    sep="\t",
    index_col=False,
    skiprows=encori_skip,
    low_memory=False,
)
# Misalignment guard. When the trailing-tab defect shifts the columns, geneType stops
# holding biotypes and starts holding chromosomes, so requiring lncRNA to be present and
# dominant catches that without hard-coding the full set of biotypes ENCORI may return.
_biotypes = encori["geneType"].dropna()
_lnc_share = (_biotypes == "lncRNA").mean() if len(_biotypes) else 0.0
if _lnc_share < 0.5:
    raise ValueError(
        "ENCORI geneType is not predominantly lncRNA "
        f"(share {_lnc_share:.3f}, values {sorted(set(_biotypes))[:8]}); "
        "the columns are probably misaligned again"
    )

# ENCORI answers a geneType=lncRNA query with some TEC ("to be experimentally
# confirmed") rows as well, which are not lncRNAs. The shipped export contains none, so
# dropping them keeps any substituted table comparable to it on biotype and leaves gene
# coverage as the only thing that differs.
_dropped = encori[encori["geneType"] != "lncRNA"]
if len(_dropped):
    print(
        f"   dropped {len(_dropped):,} non-lncRNA rows "
        f"({_dropped['geneName'].nunique()} genes, biotypes "
        f"{sorted(set(_dropped['geneType'].dropna()))})"
    )
encori = encori[encori["geneType"] == "lncRNA"].copy()

encori["mirna_precursor"] = encori["miRNAname"].str.lower().str.replace(r"-(3p|5p)$", "", regex=True)
encori_agg = encori.groupby(["miRNAname", "mirna_precursor", "geneName"], as_index=False).agg(
    clip_exp_num=("clipExpNum", "max"),
    mre_sites=("start", "count"),
)
encori_agg.to_parquet(DATA / "encori_lncrna_mirna_mapped.parquet", index=False)
print(f"   ENCORI mapped lncRNA-miRNA pairs: {len(encori_agg):,} ({encori_agg['geneName'].nunique()} lncRNAs, {encori_agg['miRNAname'].nunique()} miRNAs)")
print("PHASE 1 DATA PREPARATION COMPLETE.")
