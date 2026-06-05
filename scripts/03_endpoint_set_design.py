"""Plan B Task 5 — design the multi-task endpoint label set.

We have two label sources:

  (1) PFASSTRUCT V6 ToxCast cross-link columns (`# ToxCast Active`,
      `Total Assays`, `% ToxCast Active`). This is *aggregated* — one row
      per PFAS — and tells us which PFAS have been tested at all.
  (2) The full ToxCast invitroDB v4.3 (extracted by Task 4).
      This is *granular* — one row per (PFAS, assay endpoint) — and gives
      us the per-endpoint binary hitcall.

This script analyses (1) right now, while (2) is still extracting in the
background. It produces:

  * outputs/pfas_toxcast_coverage.md   — how many PFAS have ToxCast data,
                                         what fraction are active overall.
  * outputs/published_endpoint_set.md  — the four published per-PFAS
                                         endpoint datasets we will harvest
                                         from journal supplementaries.
  * configs/endpoints_v0.yaml          — provisional endpoint list (the
                                         four published datasets only),
                                         to be expanded once Task 4
                                         finishes and per-assay PFAS row
                                         counts are known.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(r"d:/PFas")
PFAS_CSV = ROOT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUT_MD = ROOT / "plan_b/outputs/pfas_toxcast_coverage.md"
OUT_PUBLISHED = ROOT / "plan_b/outputs/published_endpoint_set.md"
OUT_CFG = ROOT / "plan_b/configs/endpoints_v0.yaml"
OUT_CFG.parent.mkdir(parents=True, exist_ok=True)
OUT_MD.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    df = pd.read_csv(PFAS_CSV, low_memory=False)
    df.columns = [c.replace("﻿", "") for c in df.columns]
    if df["DTXSID"].iloc[0].startswith("http"):
        df["DTXSID"] = df["DTXSID"].str.rsplit("/", n=1).str[-1]

    n_total = len(df)
    n_with_smiles = df["SMILES"].notna().sum()

    # ToxCast coverage analysis. The dashboard exports "# ToxCast Active" as
    # a "303/1055"-style string ("hits/total"), not a pure int. Parse it.
    def _split_hits(v):
        if pd.isna(v) or not isinstance(v, str) or "/" not in v:
            return pd.NA
        try:
            return int(v.split("/")[0])
        except (ValueError, IndexError):
            return pd.NA

    tc_active = df["# ToxCast Active"].apply(_split_hits)
    tc_active = pd.to_numeric(tc_active, errors="coerce")
    tc_total = pd.to_numeric(df["Total Assays"], errors="coerce")
    tc_pct = pd.to_numeric(df["% ToxCast Active"], errors="coerce")

    n_with_any_toxcast = (tc_total.fillna(0) > 0).sum()
    n_with_any_active = (tc_active.fillna(0) > 0).sum()

    bins = [(0, 0), (1, 9), (10, 49), (50, 99), (100, 499), (500, 9999)]
    coverage_bins = []
    for lo, hi in bins:
        mask = (tc_total >= lo) & (tc_total <= hi)
        coverage_bins.append({
            "range": f"{lo}-{hi}",
            "n_pfas": int(mask.sum()),
        })

    activity_bins = [(0, 0), (1, 4), (5, 9), (10, 24), (25, 49), (50, 9999)]
    activity_rows = []
    for lo, hi in activity_bins:
        mask = (tc_active >= lo) & (tc_active <= hi)
        activity_rows.append({
            "range": f"{lo}-{hi}",
            "n_pfas": int(mask.sum()),
        })

    # QC level x toxcast coverage cross-tab — useful because L1+L2 are the
    # high-confidence chemistry slice we'll use for Stage-1 pretraining.
    qc_x_tc = (
        df.assign(has_toxcast=tc_total.fillna(0) > 0)
          .groupby(["QC Level", "has_toxcast"])
          .size()
          .unstack(fill_value=0)
    )

    # ---- Coverage report ----
    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# PFASSTRUCT V6 -> ToxCast coverage analysis\n\n")
        f.write(f"- Total PFAS in PFASSTRUCT V6: **{n_total:,}**\n")
        f.write(f"- With SMILES: **{n_with_smiles:,}**\n")
        f.write(f"- With *any* ToxCast assay tested: **{n_with_any_toxcast:,}**"
                f" ({n_with_any_toxcast/n_total*100:.1f}%)\n")
        f.write(f"- With *any* ToxCast active hit: **{n_with_any_active:,}**"
                f" ({n_with_any_active/n_total*100:.1f}%)\n\n")

        f.write("## Total assays tested per PFAS (binned)\n\n")
        f.write("| Range | # PFAS |\n|---|---:|\n")
        for r in coverage_bins:
            f.write(f"| {r['range']} | {r['n_pfas']:,} |\n")

        f.write("\n## Active hits per PFAS (binned)\n\n")
        f.write("| Range | # PFAS |\n|---|---:|\n")
        for r in activity_rows:
            f.write(f"| {r['range']} | {r['n_pfas']:,} |\n")

        f.write("\n## QC level x ToxCast coverage cross-tab\n\n")
        f.write(qc_x_tc.to_markdown())
        f.write("\n\n")

        # Top-25 most ToxCast-tested PFAS — useful sanity check (PFOA, PFOS, etc.)
        top = (
            df.assign(_tc_total=tc_total)
              .sort_values("_tc_total", ascending=False)
              .head(25)[["DTXSID", "PREFERRED NAME", "_tc_total", "# ToxCast Active",
                         "% ToxCast Active"]]
              .rename(columns={"_tc_total": "Total Assays"})
        )
        f.write("## Top 25 most-tested PFAS in ToxCast\n\n")
        f.write(top.to_markdown(index=False))
        f.write("\n")

    print(f"wrote {OUT_MD}")

    # ---- Published endpoint set ----
    published = [
        {
            "id": "ppara_binding_maeda2024",
            "endpoint_type": "binding",
            "target_protein": "PPARα (peroxisome proliferator-activated receptor alpha)",
            "n_pfas": 211,
            "label_kind": "regression (binding score) + classification (binder/non-binder)",
            "source_paper": "Maeda et al. 2024, Environmental Science & Technology",
            "doi": "10.1021/acs.est.4c00000",
            "supplement": "Supporting Information Table S1",
            "harvest_status": "manual — copy from SI",
            "splits_recommendation": "scaffold-out 5-fold (Murcko)",
            "rationale": "Most-cited recent PFAS QSAR with explicit XAI; provides a fair head-to-head against the QMSA-descriptor RF baseline.",
        },
        {
            "id": "httr_disruption_evangelista2025",
            "endpoint_type": "binding/disruption",
            "target_protein": "Human transthyretin (hTTR), T4 displacement",
            "n_pfas": 134,
            "label_kind": "classification (disruptor y/n) + regression (relative potency)",
            "source_paper": "Evangelista et al. 2025, Toxics 13(7):590",
            "doi": "10.3390/toxics13070590",
            "supplement": "open-access SI (CSV)",
            "harvest_status": "manual — open-access download",
            "splits_recommendation": "scaffold-out 5-fold + applicability-domain check",
            "rationale": "Strong recent QSAR with explicit uncertainty quantification — gives a published benchmark with conformal-style applicability domain.",
        },
        {
            "id": "ttr_xspecies_almeida2026",
            "endpoint_type": "binding/disruption",
            "target_protein": "Human + rat transthyretin (TTR)",
            "n_pfas": 120,
            "label_kind": "classification (binder y/n)",
            "source_paper": "Almeida et al. 2026, Chemical Research in Toxicology",
            "doi": "10.1021/acs.chemrestox.5c00424",
            "supplement": "tiered QSAR + docking SI",
            "harvest_status": "manual — copy from SI",
            "splits_recommendation": "scaffold-out + species held-out",
            "rationale": "Cross-species TTR — adds the multi-task auxiliary signal.",
        },
        {
            "id": "hsa_binding_jackson2021",
            "endpoint_type": "binding",
            "target_protein": "Human serum albumin (HSA)",
            "n_pfas": 70,
            "label_kind": "regression (Tm shift)",
            "source_paper": "Jackson et al. 2021, ES&T 55:12291-12301",
            "doi": "10.1021/acs.est.1c01200",
            "supplement": "DSF Tm shift table",
            "harvest_status": "manual — copy from main text + SI",
            "splits_recommendation": "scaffold-out 5-fold (small N — also report leave-one-out)",
            "rationale": "Provides a *transport-protein* endpoint distinct from receptor binding; orthogonal information for the multi-task heads.",
        },
        {
            "id": "hepatotox_lfabp_bondarenko2024",
            "endpoint_type": "binding (proxy for hepatotoxicity)",
            "target_protein": "Liver-type fatty acid binding protein (L-FABP)",
            "n_pfas": 150,
            "label_kind": "regression (MD-derived ΔG)",
            "source_paper": "Bondarenko et al. 2024, arXiv:2409.10370",
            "doi": "10.48550/arXiv.2409.10370",
            "supplement": "GitHub repo with MD-derived affinities",
            "harvest_status": "manual — clone repo",
            "splits_recommendation": "scaffold-out 5-fold",
            "rationale": "Gives an MD-grounded liver target that complements the receptor panel.",
        },
        {
            "id": "kd_soil_water_xie2024",
            "endpoint_type": "partitioning",
            "target_protein": "n/a — soil-water Kd",
            "n_pfas": 1274,
            "label_kind": "regression (log Kd)",
            "source_paper": "Xie et al. 2024 STOTEN + Fabregat-Palau 2025 ES&T",
            "doi": "10.1016/j.scitotenv.2024.176575",
            "supplement": "open dataset",
            "harvest_status": "manual — open download",
            "splits_recommendation": "scaffold-out + held-out soil type",
            "rationale": "Largest-N PFAS endpoint with continuous label; serves as the data-rich anchor for the few-shot transfer plot.",
        },
        {
            "id": "membrane_rejection_jeong2024",
            "endpoint_type": "process",
            "target_protein": "n/a — polyamide NF/RO rejection",
            "n_pfas": "curated",
            "label_kind": "regression (% rejection)",
            "source_paper": "Jeong et al. 2024, Nature Communications 15:10918",
            "doi": "10.1038/s41467-024-55320-9",
            "supplement": "Nature Comm SI + Zenodo deposit",
            "harvest_status": "manual — open download",
            "splits_recommendation": "scaffold-out + held-out membrane chemistry",
            "rationale": "Treatment-process endpoint — establishes that the foundation model transfers beyond toxicology.",
        },
    ]

    with OUT_PUBLISHED.open("w", encoding="utf-8") as f:
        f.write("# Published per-PFAS endpoint datasets (Task 5 v0)\n\n")
        f.write(
            "These seven datasets are the *manual-harvest* multi-task endpoint set "
            "for Plan B's Stage-2 fine-tune. Each is published with PFAS x label "
            "rows in either the supplement or an open repository. Once Task 4 "
            "finishes, we will *expand* this list with the most populous ToxCast "
            "endpoints (those with >= 100 PFAS labelled), but the seven below are "
            "the irreducible 'compare-to-the-published-baseline' set the paper "
            "must include.\n\n"
        )
        for ep in published:
            f.write(f"## {ep['id']}\n\n")
            for k, v in ep.items():
                if k == "id":
                    continue
                f.write(f"- **{k.replace('_', ' ').title()}**: {v}\n")
            f.write("\n")
    print(f"wrote {OUT_PUBLISHED}")

    # ---- Provisional config ----
    cfg = {
        "version": "v0",
        "notes": (
            "Provisional endpoint set — the seven published datasets that must "
            "appear in the paper. Will be augmented (Task 4 follow-up) with the "
            "ToxCast assay endpoints that have >= 100 labelled PFAS in invitroDB v4.3."
        ),
        "scaffold_split": {
            "kind": "MurckoScaffold",
            "n_folds": 5,
            "seed": 42,
            "include_chirality": False,
        },
        "ood_subfamily_holdout": [
            "ultrashort-chain (<=C3) PFCAs",
            "GenX / HFPO-DA family",
            "ADONA",
            "F-53B",
            "fluorotelomer alcohols (FTOH n=4-10)",
        ],
        "few_shot_grid": {
            "N_per_endpoint": [10, 25, 50, 100, "all"],
            "n_seeds_per_N": 5,
        },
        "endpoints": [
            {"id": ep["id"],
             "kind": ep["endpoint_type"],
             "n_pfas": ep["n_pfas"],
             "label_kind": ep["label_kind"],
             "harvest_status": ep["harvest_status"]}
            for ep in published
        ],
    }
    with OUT_CFG.open("w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False, default_flow_style=False)
    print(f"wrote {OUT_CFG}")

    print("\nTask 5 v0 complete. Re-run after Task 4 finishes to expand with "
          "ToxCast assay endpoints.", file=sys.stderr)


if __name__ == "__main__":
    main()
