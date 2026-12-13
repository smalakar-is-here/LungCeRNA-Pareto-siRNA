import concurrent.futures
import gzip
import hashlib
import io
import json
import pathlib
import sys
import tarfile
import time
import urllib.request

import numpy as np
import pandas as pd

UA = "LungCeRNA-Pareto-siRNA/1.0 (+https://github.com/smalakar-is-here/LungCeRNA-Pareto-siRNA)"
ROOT = pathlib.Path(__file__).resolve().parents[2]  # repository root
DATA = ROOT / "data"    # raw inputs + intermediate tables (git-ignored)
BUILD = ROOT / "build"  # regenerated figures/manuscript artefacts (git-ignored)
PROJ = DATA / "project_data/01_tcga_luad_lusc"
OUT = DATA
OUT.mkdir(parents=True, exist_ok=True)


# Offline cache. The GDC bundle for a batch is keyed by the batch's id list, which is
# deterministic given the manifests and clinical tables, so a cache populated on one machine
# is reusable on another. This exists because the compute host has no outbound internet:
# populate the cache where there is network access with --download-only, copy data/gdc_cache/
# across, then run normally. With no cache present the behaviour is unchanged.
CACHE = DATA / "gdc_cache"
DOWNLOAD_ONLY = "--download-only" in sys.argv


def _cache_path(ids):
    key = hashlib.sha1(json.dumps(ids, sort_keys=False).encode("utf-8")).hexdigest()
    return CACHE / f"gdc_batch_{key}.tar"


def _tar_is_complete(blob):
    """True if blob is a readable archive. A dropped connection yields a short read
    rather than an exception, so length alone does not prove the body arrived."""
    if not blob:
        return False
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
            return any(m.isfile() for m in tf.getmembers())
    except Exception:
        return False


def fetch_gdc_batch(ids, retries=4):
    cached = _cache_path(ids)
    if cached.exists():
        blob = cached.read_bytes()
        if _tar_is_complete(blob):
            return blob
        # A truncated body was cached by an earlier run. Discard and refetch.
        print(f"  cache entry {cached.name} is truncated, refetching", flush=True)
        cached.unlink()

    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(
                "https://api.gdc.cancer.gov/data",
                data=json.dumps({"ids": ids}).encode("utf-8"),
                headers={"User-Agent": UA, "Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                expect = int(resp.headers.get("Content-Length") or 0)
                blob = resp.read()
            if expect and len(blob) != expect:
                raise OSError(
                    f"short read: {len(blob)} of {expect} bytes for batch of {len(ids)}"
                )
            if not _tar_is_complete(blob):
                raise OSError(f"incomplete archive: {len(blob)} bytes")

            # Write to a temporary name and rename, so an interrupted write never
            # leaves a half-written file that a later run would trust.
            CACHE.mkdir(parents=True, exist_ok=True)
            tmp = cached.with_suffix(".tar.part")
            tmp.write_bytes(blob)
            tmp.replace(cached)
            return blob
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2 * (attempt + 1))


def parse_rna_tar(blob, id_to_sample):
    results = {}
    gene_meta = None
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".tsv"):
                continue
            parts = m.name.split("/")
            fid = parts[0] if len(parts) > 1 else ""
            if fid not in id_to_sample:
                continue
            sample_id = id_to_sample[fid]
            f = tf.extractfile(m)
            lines = f.read().decode("utf-8", errors="ignore").splitlines()
            # Skip comment line starting with # and header
            genes = []
            types = []
            tpms = []
            for ln in lines:
                if not ln or ln.startswith("#") or ln.startswith("gene_id") or ln.startswith("N_"):
                    continue
                cols = ln.split("\t")
                if len(cols) < 7:
                    continue
                gtype = cols[2]
                if gtype not in ("protein_coding", "lncRNA"):
                    continue
                genes.append(cols[1])
                types.append(gtype)
                tpms.append(float(cols[6]))  # tpm_unstranded
            if gene_meta is None:
                gene_meta = (genes, types)
            results[sample_id] = np.array(tpms, dtype=np.float32)
    return results, gene_meta


def parse_mirna_tar(blob, id_to_sample):
    results = {}
    mirna_names = None
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:*") as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.endswith(".txt"):
                continue
            parts = m.name.split("/")
            fid = parts[0] if len(parts) > 1 else ""
            if fid not in id_to_sample:
                continue
            sample_id = id_to_sample[fid]
            f = tf.extractfile(m)
            lines = f.read().decode("utf-8", errors="ignore").splitlines()
            names = []
            rpms = []
            for ln in lines[1:]:
                cols = ln.split("\t")
                if len(cols) < 3:
                    continue
                names.append(cols[0])
                rpms.append(float(cols[2]))  # reads_per_million_miRNA_mapped
            if mirna_names is None:
                mirna_names = names
            results[sample_id] = np.array(rpms, dtype=np.float32)
    return results, mirna_names


CLIN_FIELDS = ",".join([
    "submitter_id",
    "demographic.vital_status",
    "demographic.days_to_death",
    "diagnoses.days_to_last_follow_up",
    "follow_ups.days_to_follow_up",
])


def _clinical_cache_path(project):
    return CACHE / f"gdc_clinical_{project.lower().replace('-', '_')}.json"


# The survival table is pinned to one GDC data release. GDC's API serves only the
# current release, so a past release cannot be re-requested: pinning works forward,
# by naming the release, archiving the raw response and deriving from that archive
# thereafter. Set GDC_RELEASE_PIN to the release a result was computed on; a later
# release then refuses to overwrite the archive silently.
GDC_RELEASE_PIN = "46.0"


def gdc_data_release():
    """Live GDC data release, as 'major.minor'."""
    req = urllib.request.Request(
        "https://api.gdc.cancer.gov/status", headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=60) as resp:
        v = json.loads(resp.read().decode("utf-8"))["data_release_version"]
    return f"{v['major']}.{v['minor']}", v.get("release_date", "not recorded")


def fetch_clinical(project):
    """Case-level clinical records for one TCGA project.

    Returns the archived response when one exists, so the derived survival table is
    reproducible from the archive alone and does not drift when GDC publishes a new
    release. A fresh fetch records the release it came from and refuses to replace an
    archive that was built on a different one unless --repin is passed.
    """
    cached = _clinical_cache_path(project)
    if cached.exists():
        blob = json.loads(cached.read_text(encoding="utf-8"))
        # Archives written before release pinning hold a bare list.
        if isinstance(blob, list):
            if blob:
                print(f"  [{project}] archive has no recorded GDC release; "
                      f"treating as unpinned", flush=True)
                return blob
        elif blob.get("hits"):
            print(f"  [{project}] clinical archive pinned to GDC release "
                  f"{blob.get('gdc_data_release')} ({blob.get('release_date')})",
                  flush=True)
            return blob["hits"]

    live_release, release_date = gdc_data_release()
    if live_release != GDC_RELEASE_PIN and "--repin" not in sys.argv:
        raise SystemExit(
            f"GDC is serving release {live_release} but this analysis is pinned to "
            f"{GDC_RELEASE_PIN}, and no archive exists for {project}. Survival times "
            f"change between releases, so refusing to build the table silently. "
            f"Restore data/gdc_cache/gdc_clinical_*.json from the campaign record, or "
            f"rerun with --repin and update GDC_RELEASE_PIN to {live_release}."
        )

    body = {
        "filters": {"op": "in", "content": {
            "field": "cases.project.project_id", "value": [project]}},
        "fields": CLIN_FIELDS,
        "format": "JSON",
        "size": "5000",
    }
    req = urllib.request.Request(
        "https://api.gdc.cancer.gov/cases",
        data=json.dumps(body).encode("utf-8"),
        headers={"User-Agent": UA, "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        hits = json.loads(resp.read().decode("utf-8"))["data"]["hits"]
    if not hits:
        raise OSError(f"no clinical records returned for {project}")
    CACHE.mkdir(parents=True, exist_ok=True)
    archive = {
        "project": project,
        "gdc_data_release": live_release,
        "release_date": release_date,
        "api_endpoint": "https://api.gdc.cancer.gov/cases",
        "fields": CLIN_FIELDS,
        "fetched_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "n_cases": len(hits),
        "hits": hits,
    }
    print(f"  [{project}] fetched {len(hits)} cases from GDC release "
          f"{live_release} ({release_date})", flush=True)
    tmp = cached.with_suffix(".json.part")
    tmp.write_text(json.dumps(archive), encoding="utf-8")
    tmp.replace(cached)
    return hits


def _overall_survival(hit):
    """Return (os_days, os_event) for one case.

    A death contributes days_to_death. For a living patient the follow-up time is
    the longest recorded one: days_to_last_follow_up on the diagnosis is null for
    most LUAD cases, while the follow_ups entity carries the real values, which is
    why a derivation reading only the diagnosis loses roughly 300 LUAD cases.
    """
    dem = hit.get("demographic") or {}
    if (dem.get("vital_status") or "").strip() == "Dead":
        days = dem.get("days_to_death")
        return (float(days), 1) if days not in (None, "") else (None, None)

    candidates = [f.get("days_to_follow_up") for f in (hit.get("follow_ups") or [])]
    candidates += [d.get("days_to_last_follow_up") for d in (hit.get("diagnoses") or [])]
    candidates = [float(c) for c in candidates if c not in (None, "")]
    return (max(candidates), 0) if candidates else (None, None)


def build_survival_complete(sub, paired_cases):
    """Write tcga_<sub>_survival_complete.csv for the paired-tumor cohort.

    Kept rows have a known, strictly positive survival time. The downstream stages
    apply the same `os_days > 0` filter, so the table and the analysis agree rather
    than the table carrying rows the models silently drop.

    Against the traceability workbook this reproduces LUAD exactly, 497 cases with
    180 events. LUSC comes out at 477 with 203 against a recorded 478 and 204: each
    cohort holds exactly one death recorded at day 0, and the published LUSC count
    evidently kept its day-0 death while the published LUAD count did not. No single
    rule reproduces both, so the consistent rule is used and the one-case difference
    is documented rather than fitted to. The affected LUSC case is TCGA-77-A5GB.
    """
    project = f"TCGA-{sub.upper()}"
    paired = set(paired_cases)
    rows = []
    for hit in fetch_clinical(project):
        case = hit.get("submitter_id")
        if case not in paired:
            continue
        os_days, os_event = _overall_survival(hit)
        if os_days is None or os_days <= 0:
            continue
        rows.append({"submitter_id": case, "os_days": os_days, "os_event": os_event})

    df = pd.DataFrame(rows).sort_values("submitter_id").reset_index(drop=True)
    out = OUT / f"tcga_{sub}_survival_complete.csv"
    df.to_csv(out, index=False)

    # Provenance sidecar, so the release behind these survival times travels with the
    # table. The absence of such a record for the published run is exactly why its
    # LUAD numbers cannot be reconstructed.
    archive = _clinical_cache_path(project)
    blob = json.loads(archive.read_text(encoding="utf-8")) if archive.exists() else {}
    meta = {
        "cohort": project,
        "gdc_data_release": (blob.get("gdc_data_release", "not recorded")
                             if isinstance(blob, dict) else "not recorded"),
        "release_date": (blob.get("release_date", "not recorded")
                         if isinstance(blob, dict) else "not recorded"),
        "clinical_archive": archive.name,
        "paired_primary_tumor_cases": len(paired),
        "cases_with_os": int(len(df)),
        "events": int(df["os_event"].sum()),
        "rule": ("os_days = days_to_death for deaths, else max of "
                 "follow_ups.days_to_follow_up and diagnoses.days_to_last_follow_up; "
                 "kept where os_days > 0"),
    }
    (OUT / f"tcga_{sub}_survival_provenance.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8")

    print(f"[{sub.upper()} survival] {len(df)} cases with OS, "
          f"{int(df['os_event'].sum())} events, GDC release "
          f"{meta['gdc_data_release']} -> {out.name}", flush=True)
    return df


def download_subtype(sub):
    t0 = time.time()
    rna_m = pd.read_csv(PROJ / f"tcga_{sub}_rnaseq_star_counts_gdc_manifest.tsv", sep="\t")
    mir_m = pd.read_csv(PROJ / f"tcga_{sub}_mirnaseq_counts_gdc_manifest.tsv", sep="\t")
    clin = pd.read_csv(PROJ / f"tcga_{sub}_clinical_survival.csv")

    rna_t = rna_m[rna_m["sample_type"] == "Primary Tumor"].drop_duplicates("case_submitter_id")
    rna_n = rna_m[rna_m["sample_type"] == "Solid Tissue Normal"].drop_duplicates("case_submitter_id")
    mir_t = mir_m[mir_m["sample_type"] == "Primary Tumor"].drop_duplicates("case_submitter_id")
    mir_n = mir_m[mir_m["sample_type"] == "Solid Tissue Normal"].drop_duplicates("case_submitter_id")

    paired_cases = sorted(set(rna_t["case_submitter_id"]) & set(mir_t["case_submitter_id"]) & set(clin["submitter_id"]))
    rna_sel = pd.concat([
        rna_t[rna_t["case_submitter_id"].isin(paired_cases)],
        rna_n,
    ], ignore_index=True)
    mir_sel = pd.concat([
        mir_t[mir_t["case_submitter_id"].isin(paired_cases)],
        mir_n,
    ], ignore_index=True)

    # Save sample metadata
    rna_sel[["id", "case_submitter_id", "sample_submitter_id", "sample_type"]].to_csv(
        OUT / f"tcga_{sub}_rna_samples.csv", index=False
    )
    mir_sel[["id", "case_submitter_id", "sample_submitter_id", "sample_type"]].to_csv(
        OUT / f"tcga_{sub}_mirna_samples.csv", index=False
    )

    # Survival table for the paired cohort. Stages 04 and 08 read this file, and the
    # traceability workbook already names this script as its source.
    build_survival_complete(sub, paired_cases)

    if DOWNLOAD_ONLY:
        for col_ids, size in ((list(mir_sel["id"]), 100), (list(rna_sel["id"]), 40)):
            batches = [col_ids[i : i + size] for i in range(0, len(col_ids), size)]
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
                for n, _ in enumerate(ex.map(fetch_gdc_batch, batches), 1):
                    if n % 4 == 0 or n == len(batches):
                        print(f"  [{sub.upper()} cache] {n}/{len(batches)} batches", flush=True)
        print(f"[{sub.upper()}] cache populated in {time.time()-t0:.1f}s")
        return

    # Fetch miRNA-seq (fast — small files, 100 per batch)
    mir_out = OUT / f"tcga_{sub}_mirna_rpm.parquet"
    if not mir_out.exists():
        id_to_s = dict(zip(mir_sel["id"], mir_sel["sample_submitter_id"]))
        ids = list(id_to_s.keys())
        batches = [ids[i : i + 100] for i in range(0, len(ids), 100)]
        all_mir = {}
        mnames = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=5) as ex:
            futs = [ex.submit(fetch_gdc_batch, b) for b in batches]
            for fut in concurrent.futures.as_completed(futs):
                res, mn = parse_mirna_tar(fut.result(), id_to_s)
                all_mir.update(res)
                if mnames is None and mn is not None:
                    mnames = mn
        df_mir = pd.DataFrame(all_mir, index=mnames)
        df_mir.to_parquet(mir_out)
        print(f"[{sub.upper()} miRNA] {df_mir.shape} saved in {time.time()-t0:.1f}s")
    else:
        print(f"[{sub.upper()} miRNA] already exists")

    # Fetch RNA-seq TPM (protein_coding + lncRNA, 40 files per batch, 6 workers)
    rna_out = OUT / f"tcga_{sub}_rna_tpm.parquet"
    if not rna_out.exists():
        t1 = time.time()
        id_to_s = dict(zip(rna_sel["id"], rna_sel["sample_submitter_id"]))
        ids = list(id_to_s.keys())
        batches = [ids[i : i + 40] for i in range(0, len(ids), 40)]
        all_rna = {}
        gmeta = None
        with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
            futs = [ex.submit(fetch_gdc_batch, b) for b in batches]
            done = 0
            for fut in concurrent.futures.as_completed(futs):
                res, gm = parse_rna_tar(fut.result(), id_to_s)
                all_rna.update(res)
                if gmeta is None and gm is not None:
                    gmeta = gm
                done += 1
                if done % 4 == 0 or done == len(batches):
                    print(f"  [{sub.upper()} RNA] batch {done}/{len(batches)} ({len(all_rna)} samples, {time.time()-t1:.1f}s)", flush=True)
        genes, types = gmeta
        df_rna = pd.DataFrame(all_rna)
        df_rna.insert(0, "gene_type", types)
        df_rna.insert(0, "gene_name", genes)
        # Deduplicate gene_name by keeping highest mean expression row
        sample_cols = list(all_rna.keys())
        df_rna["_mean"] = df_rna[sample_cols].mean(axis=1)
        df_rna = df_rna.sort_values("_mean", ascending=False).drop_duplicates("gene_name").drop(columns=["_mean"])
        df_rna = df_rna.set_index("gene_name")
        df_rna.to_parquet(rna_out)
        print(f"[{sub.upper()} RNA] {df_rna.shape} saved in {time.time()-t1:.1f}s")
    else:
        print(f"[{sub.upper()} RNA] already exists")


if __name__ == "__main__":
    for sub in ["luad", "lusc"]:
        download_subtype(sub)
    print("FULL TCGA-LUAD & TCGA-LUSC FETCH COMPLETE.")
