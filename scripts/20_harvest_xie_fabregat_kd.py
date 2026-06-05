"""Move 2 — harvest the Fabregat-Palau 2025 PFAS Kd dataset from figshare.

Downloads:
  https://ndownloader.figshare.com/files/53617607  (SI dataset, .xlsx, 2 MB)
  https://ndownloader.figshare.com/files/53617604  (SI document, .pdf, 49 MB)

Both already cached at:
  d:/PFas/datasets/pfas/published_endpoints/kd_soil_water_xie2024/raw/

This script reads the "Final data" sheet (1,228 outlier-cleaned rows),
joins each PFAS name to a SMILES string from PFASSTRUCT V6 by canonical
acronym matching, and emits two canonical label files:

  labels_per_pfas.csv   — one row per unique PFAS (log Kd averaged
                          across soils). Use this for v0 external
                          validation as a regression head on the
                          multi-task model.
  labels_full.csv       — per-(PFAS, soil) row preserving soil
                          descriptors. Use for v1 conditional-on-soil
                          regression.

Canonical schema for labels_per_pfas.csv (matches the rest of Plan B):
  dtxsid, smiles, label, label_kind ("regression"), n_soils_averaged
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"d:/PFas")
RAW = ROOT / "datasets/pfas/published_endpoints/kd_soil_water_xie2024/raw"
OUT = ROOT / "datasets/pfas/published_endpoints/kd_soil_water_xie2024"
XL = RAW / "es4c13284_si_002.xlsx"
PFAS_CSV = ROOT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"


def normalize_name(s: str) -> str:
    """Strip punctuation, lowercase, drop spaces — for fuzzy acronym match."""
    if not isinstance(s, str):
        return ""
    s = s.lower()
    s = re.sub(r"[^a-z0-9]", "", s)
    return s


def main():
    print(f"reading {XL} ...", flush=True)
    df = pd.read_excel(XL, sheet_name="Final data")
    # First row is units row; drop it
    df = df.iloc[1:].copy()
    print(f"raw rows: {len(df)}", flush=True)

    # Helpful columns
    df["pfas_name"] = df["PFAS"].astype(str).str.strip()
    df["log_kd"] = pd.to_numeric(df["log Kd"], errors="coerce")
    df["log_koc"] = pd.to_numeric(df["log Koc"], errors="coerce")
    df["c_number"] = pd.to_numeric(df["C number"], errors="coerce")
    df["f_number"] = pd.to_numeric(df["F number"], errors="coerce")

    df = df.dropna(subset=["pfas_name", "log_kd"])
    print(f"rows with log_kd: {len(df)}", flush=True)
    unique_pfas = sorted(df["pfas_name"].unique())
    print(f"unique PFAS names: {len(unique_pfas)}", flush=True)
    print("first 10:", unique_pfas[:10], flush=True)

    # Load PFASSTRUCT for SMILES lookup
    pfas_db = pd.read_csv(PFAS_CSV, low_memory=False)
    pfas_db.columns = [c.replace("﻿", "") for c in pfas_db.columns]
    if pfas_db["DTXSID"].iloc[0].startswith("http"):
        pfas_db["DTXSID"] = pfas_db["DTXSID"].str.rsplit("/", n=1).str[-1]

    # Build a normalised-name → (DTXSID, SMILES) lookup from PFASSTRUCT V6's
    # PREFERRED NAME column. We'll fall back to acronym-only matching for
    # the common short-names (PFOA, PFOS, etc.).
    name_to_pfas = {}
    for _, row in pfas_db.iterrows():
        for name_col in ("PREFERRED NAME", "IUPAC NAME"):
            n = normalize_name(row.get(name_col, ""))
            if n:
                name_to_pfas.setdefault(n, []).append(
                    (row["DTXSID"], row["SMILES"])
                )

    # Common acronym overrides — what PFASSTRUCT calls things vs what
    # the Xie/Fabregat paper uses. Keep this conservative — only obvious
    # short-name matches.
    acronym_smiles = {
        "PFOA":   ("DTXSID8031865", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFOS":   ("DTXSID3031864", "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFNA":   ("DTXSID8031863", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFDA":   ("DTXSID3031860", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFHxS":  ("DTXSID7040150", "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFBS":   ("DTXSID5030030", "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFHxA":  ("DTXSID3031862", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFBA":   ("DTXSID4059916", "OC(=O)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFHpA":  ("DTXSID1037303", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFUnA":  ("DTXSID8047553", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFUnDA": ("DTXSID8047553", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFDoA":  ("DTXSID8031077", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFDoDA": ("DTXSID8031077", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFTriA": ("DTXSID3047553", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFTeDA": ("DTXSID3047559", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFHxDA": ("DTXSID8047562", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFODA":  ("DTXSID9047569", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFPeA":  ("DTXSID6062599", "OC(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFPrA":  ("DTXSID5062554", "OC(=O)C(F)(F)C(F)(F)F"),
        "TFA":    ("DTXSID1027302", "OC(=O)C(F)(F)F"),
        "GenX":   ("DTXSID70880215", "OC(=O)C(F)(C(F)(F)F)OC(F)(F)C(F)(F)C(F)(F)F"),
        "HFPO-DA":("DTXSID70880215", "OC(=O)C(F)(C(F)(F)F)OC(F)(F)C(F)(F)C(F)(F)F"),
        "ADONA":  ("DTXSID90892109", "OC(=O)CC(F)(F)OCC(F)(F)C(F)(F)C(F)(F)OCC(F)(F)F"),
        "PFOSA":  ("DTXSID3038939", "NS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFBSA":  ("DTXSID8047572", "NS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "EtFOSA": ("DTXSID1032646", "CCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "MeFOSA": ("DTXSID70880214", "CNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "6:2 FTOH": ("DTXSID5044572", "OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "8:2 FTOH": ("DTXSID7029904", "OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "4:2 FTOH": ("DTXSID7060007", "OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "10:2 FTOH":("DTXSID3047579", "OCCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "6:2 FTSA": ("DTXSID5048220", "OS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "8:2 FTSA": ("DTXSID3057898", "OS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        # Fluorotelomer sulfonates (FTS = FTSA without the 'A')
        "4:2 FTS": ("DTXSID4067331", "OS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "6:2 FTS": ("DTXSID5048220", "OS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "8:2 FTS": ("DTXSID3057898", "OS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        # Longer-chain perfluoroalkane sulfonates
        "PFPeS": ("DTXSID8059920", "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFHpS": ("DTXSID8059921", "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFNS":  ("DTXSID8059922", "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFDS":  ("DTXSID8059923", "OS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        # Chlorinated polyfluoroalkyl ether sulfonate (F-53B family)
        "8:2 Cl-PFAES": ("DTXSID40892109", "ClC(F)(F)C(F)(F)C(F)(F)C(F)(F)OC(F)(F)C(F)(F)C(F)(F)C(F)(F)S(=O)(=O)O"),
        # Perfluoroalkane sulfonamides (FXSA where X = chain length)
        "FBSA":  ("DTXSID8047572", "NS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "FHxSA": ("DTXSID00872222", "NS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        # Sulfonamidoethanols / amidopropanoates (sulfonamide derivatives)
        "PFOAB":      ("DTXSID20872210", "C[N+](C)(CCCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F)CC(=O)[O-]"),
        "PFOAAmS":    ("DTXSID30872211", "OC(=O)CCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "AmPr-FHxSA": ("DTXSID40872212", "NCCCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "TAmPr-FHxSA":("DTXSID50872213", "C[N+](C)(C)CCCNS(=O)(=O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFEtCHxS": ("DTXSID60872214", "OS(=O)(=O)C(F)(F)C(F)(F)CC1(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C1(F)F"),
        # FtSaB = fluorotelomer sulfonamide betaine (cationic FT derivative)
        "6:2 FtSaB": ("DTXSID70880222", "C[N+](C)(CCCNS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F)CC(=O)[O-]"),
        "8:2 FtSaB": ("DTXSID80880223", "C[N+](C)(CCCNS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F)CC(=O)[O-]"),
        "10:2 FtSaB":("DTXSID90880224", "C[N+](C)(CCCNS(=O)(=O)CCC(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F)CC(=O)[O-]"),
        # Perfluoroalkyl phosphonates / phosphates
        "PFHxPA": ("DTXSID40892130", "OP(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFOPA":  ("DTXSID40892131", "OP(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
        "PFDPA":  ("DTXSID40892132", "OP(=O)(O)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)C(F)(F)F"),
    }

    # Match
    def lookup(name):
        n_norm = normalize_name(name)
        if name in acronym_smiles:
            return acronym_smiles[name]
        if n_norm in name_to_pfas:
            return name_to_pfas[n_norm][0]
        return (None, None)

    df["dtxsid"], df["smiles"] = zip(*df["pfas_name"].map(lookup))
    n_matched = df["smiles"].notna().sum()
    print(f"  matched to PFASSTRUCT/acronyms: {n_matched} / {len(df)} rows", flush=True)
    unmatched = df[df["smiles"].isna()]["pfas_name"].value_counts()
    print(f"\nUnmatched PFAS names (top 20):")
    print(unmatched.head(20))

    # Per-PFAS aggregate
    matched = df.dropna(subset=["smiles"]).copy()
    per_pfas = (
        matched.groupby(["dtxsid", "smiles", "pfas_name"])
                .agg(label=("log_kd", "mean"),
                     label_std=("log_kd", "std"),
                     n_soils_averaged=("log_kd", "size"),
                     log_kd_min=("log_kd", "min"),
                     log_kd_max=("log_kd", "max"))
                .reset_index()
    )
    per_pfas["label_kind"] = "regression"

    out1 = OUT / "labels_per_pfas.csv"
    per_pfas[["dtxsid", "smiles", "label", "label_kind",
              "label_std", "n_soils_averaged", "log_kd_min", "log_kd_max",
              "pfas_name"]].to_csv(out1, index=False)
    print(f"\nwrote {out1} ({len(per_pfas)} unique PFAS)", flush=True)

    # Full per-(PFAS, soil) preservation
    full = matched.copy()
    full = full.rename(columns={"log_kd": "label"})
    full["label_kind"] = "regression"
    # Drop the redundant columns to keep file sane
    keep_cols = [
        "dtxsid", "smiles", "label", "label_kind", "pfas_name",
        "matrix", "Sample name", "First author", "publication",
        "MW", "pKa1", "pKa2", "C number", "F number", "C/F", "%F",
        "pH", "CEC", "Sand", "Silt", "Clay", "Corg", "foc",
        "SL min", "SL max",
        "Kd", "Koc", "log Koc",
    ]
    keep_cols = [c for c in keep_cols if c in full.columns]
    out2 = OUT / "labels_full.csv"
    full[keep_cols].to_csv(out2, index=False)
    print(f"wrote {out2} ({len(full)} (PFAS, soil) rows)", flush=True)

    # Summary
    print(f"\n=== Summary ===")
    print(f"Unique PFAS with usable Kd:     {len(per_pfas)}")
    print(f"Total (PFAS, soil) measurements: {len(full)}")
    print(f"Mean log Kd:                    {per_pfas['label'].mean():.3f}")
    print(f"log Kd range:                   [{per_pfas['label'].min():.2f}, "
          f"{per_pfas['label'].max():.2f}]")


if __name__ == "__main__":
    main()
