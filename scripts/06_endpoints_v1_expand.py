"""Task 12 — expand the multi-task endpoint label set with ToxCast assays
that have >= 100 PFAS labelled in invitroDB v4.3.

Joins:
    mc5.spid -> sample.spid -> sample.chid -> chemical.chid
    -> chemical.dsstox_substance_id -> intersect with PFASSTRUCT DTXSIDs
    mc5.aeid -> assay_component_endpoint.aeid (for endpoint metadata)
    assay_component_endpoint.acid -> assay_component.acid -> assay.aid

Outputs:
    plan_b/outputs/toxcast_pfas_endpoints.md   — coverage table + chosen panel
    plan_b/outputs/toxcast_pfas_endpoints.csv  — full per-aeid coverage
    plan_b/configs/endpoints_v1.yaml           — final multi-task endpoint set
                                                 (published v0 + ToxCast assays
                                                  with >= 100 PFAS)
    plan_b/data_cache/toxcast_pfas/<aeid>.csv  — per-endpoint labels.csv
                                                 (canonical 4-column schema)
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(r"d:/PFas")
INV = ROOT / "plan_b/data_cache/invitrodb"
PFAS_CSV = ROOT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"

OUT_MD = ROOT / "plan_b/outputs/toxcast_pfas_endpoints.md"
OUT_CSV = ROOT / "plan_b/outputs/toxcast_pfas_endpoints.csv"
OUT_CFG_V1 = ROOT / "plan_b/configs/endpoints_v1.yaml"
OUT_LABELS_DIR = ROOT / "plan_b/data_cache/toxcast_pfas"
OUT_LABELS_DIR.mkdir(parents=True, exist_ok=True)

CFG_V0 = ROOT / "plan_b/configs/endpoints_v0.yaml"

MIN_PFAS_PER_ENDPOINT = 100   # need enough chemicals labelled
MIN_ACTIVE_PER_ENDPOINT = 10  # need at least *some* hits — constant labels = no signal


def _read_str(parquet: Path, cols: list[str]) -> pd.DataFrame:
    """Load only the requested columns from a stringified parquet."""
    return pd.read_parquet(parquet, columns=cols)


def main():
    print(f"loading parquets from {INV} ...", flush=True)
    chemical = _read_str(INV / "chemical.parquet",
                         ["chid", "dsstox_substance_id", "casn", "chnm"])
    sample = _read_str(INV / "sample.parquet", ["spid", "chid"])
    mc4 = _read_str(INV / "mc4.parquet", ["m4id", "spid"])
    mc5 = _read_str(INV / "mc5.parquet", ["m4id", "aeid", "hitc"])
    aceacepoint = _read_str(INV / "assay_component_endpoint.parquet",
                            ["aeid", "acid", "assay_component_endpoint_name"])
    acomp = _read_str(INV / "assay_component.parquet",
                      ["acid", "aid", "assay_component_name"])
    assay = _read_str(INV / "assay.parquet",
                      ["aid", "assay_name", "organism", "tissue",
                       "cell_format", "assay_format_type"])

    print(f"  chemical: {len(chemical):,}", flush=True)
    print(f"  sample:   {len(sample):,}", flush=True)
    print(f"  mc4:      {len(mc4):,}", flush=True)
    print(f"  mc5:      {len(mc5):,}", flush=True)

    # PFAS DTXSIDs
    pfas = pd.read_csv(PFAS_CSV, low_memory=False)
    pfas.columns = [c.replace("﻿", "") for c in pfas.columns]
    if pfas["DTXSID"].iloc[0].startswith("http"):
        pfas["DTXSID"] = pfas["DTXSID"].str.rsplit("/", n=1).str[-1]
    pfas_set = set(pfas["DTXSID"].dropna().str.strip())
    print(f"  PFASSTRUCT: {len(pfas_set):,} DTXSIDs", flush=True)

    # PFAS chids in invitroDB.chemical
    chemical = chemical.dropna(subset=["dsstox_substance_id"]).copy()
    chemical["dsstox_substance_id"] = chemical["dsstox_substance_id"].str.strip()
    pfas_chem = chemical[chemical["dsstox_substance_id"].isin(pfas_set)]
    print(f"  PFAS chids in chemical: {len(pfas_chem):,}", flush=True)

    pfas_chid = set(pfas_chem["chid"].astype(str))
    pfas_spid = set(sample[sample["chid"].astype(str).isin(pfas_chid)]["spid"].astype(str))
    print(f"  PFAS spids in sample:   {len(pfas_spid):,}", flush=True)

    # Filter mc4 to PFAS spids only -> get the PFAS m4ids
    mc4_pfas = mc4[mc4["spid"].astype(str).isin(pfas_spid)].copy()
    print(f"  mc4 rows for PFAS:      {len(mc4_pfas):,}", flush=True)
    pfas_m4ids = set(mc4_pfas["m4id"].astype(str))

    # Filter mc5 to PFAS m4ids
    mc5_pfas = mc5[mc5["m4id"].astype(str).isin(pfas_m4ids)].copy()
    print(f"  mc5 rows for PFAS:      {len(mc5_pfas):,}", flush=True)

    # Join up: mc5 -> mc4 (for spid) -> sample (for chid) -> chemical
    mc5_pfas = mc5_pfas.merge(mc4_pfas[["m4id", "spid"]], on="m4id", how="left")
    mc5_pfas = mc5_pfas.merge(sample, on="spid", how="left")
    mc5_pfas = mc5_pfas.merge(
        chemical[["chid", "dsstox_substance_id", "chnm"]],
        on="chid", how="left",
    )

    # Coerce hitc to int (was stringified in extractor)
    mc5_pfas["hitc"] = pd.to_numeric(mc5_pfas["hitc"], errors="coerce")
    mc5_pfas = mc5_pfas.dropna(subset=["hitc", "aeid", "dsstox_substance_id"])

    # Per-aeid coverage
    cov = (
        mc5_pfas.groupby("aeid")
                 .agg(n_pfas=("dsstox_substance_id", "nunique"),
                      n_active=("hitc", lambda s: int((pd.to_numeric(s) >= 1).sum())),
                      n_rows=("hitc", "size"))
                 .reset_index()
                 .sort_values("n_pfas", ascending=False)
    )

    # Endpoint metadata
    aep = aceacepoint.merge(acomp, on="acid", how="left").merge(
        assay, on="aid", how="left"
    )
    cov = cov.merge(
        aep[["aeid", "assay_component_endpoint_name", "assay_name",
             "organism", "tissue", "assay_format_type"]],
        on="aeid", how="left",
    )

    cov.to_csv(OUT_CSV, index=False)
    print(f"\nwrote {OUT_CSV} ({len(cov):,} aeids covered)", flush=True)

    # Promote endpoints with enough labelled PFAS *and* non-trivial signal.
    promoted = cov[
        (cov["n_pfas"] >= MIN_PFAS_PER_ENDPOINT)
        & (cov["n_active"] >= MIN_ACTIVE_PER_ENDPOINT)
    ].copy()
    print(f"\npromoted endpoints "
          f"(n_pfas >= {MIN_PFAS_PER_ENDPOINT} AND "
          f"n_active >= {MIN_ACTIVE_PER_ENDPOINT}): "
          f"{len(promoted):,}", flush=True)
    n_dropped_constant = (
        (cov["n_pfas"] >= MIN_PFAS_PER_ENDPOINT)
        & (cov["n_active"] < MIN_ACTIVE_PER_ENDPOINT)
    ).sum()
    print(f"  dropped (data-rich but signal-poor, n_active < "
          f"{MIN_ACTIVE_PER_ENDPOINT}): {n_dropped_constant:,}",
          flush=True)

    # Per-endpoint labels.csv
    n_files_written = 0
    for _, row in promoted.iterrows():
        aeid = int(float(row["aeid"]))
        sub = mc5_pfas[mc5_pfas["aeid"] == row["aeid"]]
        # Collapse multiple rows per chemical (same DTXSID, multiple sample
        # plates) by majority hitc — most-frequent label wins.
        out = (
            sub.groupby("dsstox_substance_id")["hitc"]
               .agg(lambda s: int((s.astype(int) >= 1).any()))
               .reset_index()
               .rename(columns={"dsstox_substance_id": "dtxsid", "hitc": "label"})
        )
        # Attach SMILES from PFASSTRUCT
        out = out.merge(
            pfas[["DTXSID", "SMILES"]].rename(columns={"DTXSID": "dtxsid",
                                                        "SMILES": "smiles"}),
            on="dtxsid", how="left",
        )
        out = out.dropna(subset=["smiles"])
        out["label_kind"] = "binary"
        path = OUT_LABELS_DIR / f"aeid_{aeid}.csv"
        out[["dtxsid", "smiles", "label", "label_kind"]].to_csv(path, index=False)
        n_files_written += 1
    print(f"wrote {n_files_written:,} per-endpoint labels.csv files to "
          f"{OUT_LABELS_DIR}", flush=True)

    # Markdown summary
    top25 = promoted.head(25)
    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# ToxCast endpoints with >= "
                f"{MIN_PFAS_PER_ENDPOINT} PFAS labelled\n\n")
        f.write(f"Source: invitroDB v4.3 (extracted by Task 4).\n\n")
        f.write(f"- Total ToxCast endpoints with at least one PFAS row: "
                f"**{len(cov):,}**\n")
        f.write(f"- Endpoints with >= {MIN_PFAS_PER_ENDPOINT} distinct PFAS: "
                f"**{len(promoted):,}**\n")
        f.write(f"- Per-endpoint labels.csv files written: "
                f"**{n_files_written:,}**\n\n")
        f.write("## Top 25 most-PFAS-rich endpoints\n\n")
        f.write(top25[["aeid", "n_pfas", "n_active", "assay_name",
                       "assay_component_endpoint_name", "organism",
                       "tissue"]].to_markdown(index=False))
        f.write("\n")
    print(f"wrote {OUT_MD}", flush=True)

    # Build endpoints_v1.yaml = v0 + ToxCast assays
    if CFG_V0.exists():
        v0_cfg = yaml.safe_load(CFG_V0.read_text(encoding="utf-8"))
    else:
        v0_cfg = {"endpoints": []}

    toxcast_endpoints = []
    for _, row in promoted.iterrows():
        aeid = int(float(row["aeid"]))
        toxcast_endpoints.append({
            "id": f"toxcast_aeid_{aeid}",
            "kind": "binary",
            "n_pfas": int(row["n_pfas"]),
            "n_active": int(row["n_active"]),
            "label_kind": "binary",
            "harvest_status": "auto from invitroDB v4.3",
            "labels_csv": str((OUT_LABELS_DIR / f"aeid_{aeid}.csv").relative_to(ROOT)),
            "assay_name": str(row["assay_name"]),
            "endpoint_name": str(row["assay_component_endpoint_name"]),
            "organism": str(row["organism"]),
            "tissue": str(row["tissue"]),
        })

    v1_cfg = {
        **v0_cfg,
        "version": "v1",
        "notes": (
            f"v1 endpoint set: {len(v0_cfg.get('endpoints', []))} published + "
            f"{len(toxcast_endpoints)} ToxCast endpoints (each with >= "
            f"{MIN_PFAS_PER_ENDPOINT} distinct PFAS labelled in invitroDB v4.3)."
        ),
        "endpoints": v0_cfg.get("endpoints", []) + toxcast_endpoints,
    }
    OUT_CFG_V1.write_text(yaml.safe_dump(v1_cfg, sort_keys=False,
                                          default_flow_style=False),
                           encoding="utf-8")
    print(f"wrote {OUT_CFG_V1} (total endpoints: {len(v1_cfg['endpoints'])})",
          flush=True)


if __name__ == "__main__":
    main()
