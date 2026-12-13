#!/usr/bin/env python3
"""
Fetch and summarize DepMap CRISPR (Chronos) lung-lineage essentiality and
Open Targets lung disease association scores for the eight Pareto-prioritized
lung cancer ceRNA hub genes via the Open Targets Platform v4 GraphQL API.

Outputs:
    results/depmap_opentargets_hub_validation.json
"""

import argparse
import json
import os
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RES = ROOT / "results"

ENDPOINT = "https://api.platform.opentargets.org/api/v4/graphql"
DEFAULT_USER_AGENT = (
    "LungCeRNA-Pareto-siRNA/1.0 "
    "(+https://github.com/smalakar-is-here/LungCeRNA-Pareto-siRNA)"
)

HUB_GENES = [
    ("TFAP2A", "ENSG00000137203"),
    ("CHEK1", "ENSG00000149554"),
    ("KIF23", "ENSG00000137807"),
    ("SALL4", "ENSG00000101115"),
    ("IGF2BP3", "ENSG00000136231"),
    ("CCNE1", "ENSG00000105173"),
    ("TTLL4", "ENSG00000135912"),
    ("USP42", "ENSG00000106346"),
]

LUNG_DISEASE_KEYWORDS = ("lung", "nsclc", "pulmonary")

TARGET_QUERY = """
query TargetDepMapAndLung($ensemblId: String!) {
  target(ensemblId: $ensemblId) {
    id
    approvedSymbol
    isEssential
    depMapEssentiality {
      tissueName
      tissueId
      screens {
        depmapId
        cellLineName
        geneEffect
      }
    }
    associatedDiseases(page: {index: 0, size: 100}) {
      count
      rows {
        score
        disease {
          id
          name
        }
      }
    }
  }
}
"""


def query_opentargets(ensembl_id: str, user_agent: str, timeout: int = 30) -> dict:
    """Execute the Open Targets v4 GraphQL query for one Ensembl target ID."""
    payload = json.dumps(
        {"query": TARGET_QUERY, "variables": {"ensemblId": ensembl_id}}
    ).encode("utf-8")
    req = urllib.request.Request(
        ENDPOINT,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "User-Agent": user_agent,
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    if "errors" in body:
        raise RuntimeError(f"GraphQL error for {ensembl_id}: {body['errors']}")
    target = body.get("data", {}).get("target")
    if target is None:
        raise RuntimeError(f"No target record returned for {ensembl_id}")
    return target


def summarize_target(ensembl_id: str, target: dict) -> dict:
    """Compute lung-lineage DepMap Chronos summaries and top Open Targets lung score."""
    lung_scores = sorted(
        float(screen["geneEffect"])
        for entry in (target.get("depMapEssentiality") or [])
        if (entry.get("tissueName") or "").lower() == "lung"
        for screen in (entry.get("screens") or [])
        if screen.get("geneEffect") is not None
    )

    n_lines = len(lung_scores)
    if n_lines == 0:
        raise RuntimeError(f"No lung DepMap screens returned for {ensembl_id}")

    # Upper-middle order statistic on the sorted even-length screen vector
    median_chronos = round(lung_scores[n_lines // 2], 4)
    mean_chronos = round(sum(lung_scores) / n_lines, 4)
    pct_dependent = round(
        100.0 * sum(1 for score in lung_scores if score < -0.5) / n_lines, 1
    )

    top_ot_score = 0.0
    top_lung_disease = ""
    rows = (target.get("associatedDiseases") or {}).get("rows") or []
    for row in rows:
        disease_name = (row.get("disease") or {}).get("name") or ""
        score = float(row.get("score") or 0.0)
        if (
            any(kw in disease_name.lower() for kw in LUNG_DISEASE_KEYWORDS)
            and score > top_ot_score
        ):
            top_ot_score = round(score, 4)
            top_lung_disease = disease_name

    return {
        "ensembl_id": ensembl_id,
        "is_pan_essential": bool(target.get("isEssential")),
        "n_lung_cell_lines": n_lines,
        "depmap_lung_median_chronos": median_chronos,
        "depmap_lung_mean_chronos": mean_chronos,
        "depmap_pct_dependent_lt_neg05": pct_dependent,
        "opentargets_lung_score": top_ot_score,
        "opentargets_top_lung_disease": top_lung_disease,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Query Open Targets v4 GraphQL for DepMap lung CRISPR Chronos scores "
            "and lung disease associations for the eight prioritized hub genes."
        )
    )
    parser.add_argument(
        "--genes",
        action="append",
        metavar="SYMBOL:ENSGID",
        help=(
            "Query these genes instead of the eight published hubs; repeatable, "
            "e.g. --genes USP31:ENSG00000103404. Write them to a separate --output "
            "so the frozen validation file is left as it is."
        ),
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=RES / "depmap_opentargets_hub_validation.json",
        help="Output JSON path (default: results/depmap_opentargets_hub_validation.json).",
    )
    parser.add_argument(
        "--cache",
        type=pathlib.Path,
        default=DATA / "opentargets_depmap_raw_cache.json",
        help="Optional local JSON cache path under data/ for raw GraphQL responses.",
    )
    parser.add_argument(
        "--use-cache",
        action="store_true",
        help="Read raw GraphQL responses from --cache instead of querying the live API.",
    )
    parser.add_argument(
        "--save-cache",
        action="store_true",
        help="Save raw GraphQL responses to --cache after querying the live API.",
    )
    args = parser.parse_args()

    user_agent = os.environ.get("HTTP_USER_AGENT", DEFAULT_USER_AGENT)

    raw_cache = {}
    if args.use_cache:
        with open(args.cache, "r", encoding="utf-8") as fh:
            raw_cache = json.load(fh)

    # Which genes to query. The default is the eight hubs the published validation
    # covers, and omitting --genes reproduces it exactly. --genes is for hubs that a
    # re-derived network introduces, so they can be validated into a separate output
    # file without touching the frozen one.
    hub_genes = HUB_GENES
    if args.genes:
        hub_genes = []
        for spec in args.genes:
            if ":" not in spec:
                raise SystemExit(f"--genes expects SYMBOL:ENSGID, got {spec!r}")
            sym, ens = spec.split(":", 1)
            hub_genes.append((sym.strip(), ens.strip()))

    results = {}
    for symbol, ensembl_id in hub_genes:
        if args.use_cache and symbol in raw_cache:
            target = raw_cache[symbol]
        else:
            target = query_opentargets(ensembl_id, user_agent=user_agent)
            raw_cache[symbol] = target
        results[symbol] = summarize_target(ensembl_id, target)

    if args.save_cache:
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        with open(args.cache, "w", encoding="utf-8") as fh:
            json.dump(raw_cache, fh, indent=2)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=2)
    print(f"Wrote {len(results)} hub gene records to {args.output}")


if __name__ == "__main__":
    main()
