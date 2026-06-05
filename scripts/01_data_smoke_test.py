"""Smoke-test the four primary data sources for Plan B.

Run from anywhere:
    python d:/PFas/plan_b/scripts/01_data_smoke_test.py
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(r"d:/PFas")
DATA = PROJECT_ROOT / "datasets" / "pfas"
OUT = PROJECT_ROOT / "plan_b" / "outputs" / "data_smoke_test.json"
OUT.parent.mkdir(parents=True, exist_ok=True)

report: dict[str, Any] = {}


def section(title: str) -> None:
    print(f"\n=== {title} ===", flush=True)


# ---------------------------------------------------------------------------
# 1. PFASSTRUCT V6 — chemical structure + ToxCast cross-link table
# ---------------------------------------------------------------------------
section("PFASSTRUCT V6")
pfas_csv = DATA / "comptox_pfasstruct" / "PFASSTRUCT_v6_2026-05-09.csv"
df_pfas = pd.read_csv(pfas_csv, low_memory=False)
df_pfas.columns = [c.replace("﻿", "") for c in df_pfas.columns]

# Strip the URL prefix added by the CompTox export — we only want the DTXSID.
if df_pfas["DTXSID"].iloc[0].startswith("http"):
    df_pfas["DTXSID"] = df_pfas["DTXSID"].str.rsplit("/", n=1).str[-1]

n_total = len(df_pfas)
n_with_smiles = df_pfas["SMILES"].notna().sum()
n_with_dtxsid = df_pfas["DTXSID"].notna().sum()
n_toxcast_active = df_pfas["# ToxCast Active"].notna().sum()

print(f"records:                {n_total:,}")
print(f"with SMILES:            {n_with_smiles:,}")
print(f"with DTXSID:            {n_with_dtxsid:,}")
print(f"with ToxCast crosslink: {n_toxcast_active:,}")
print(f"columns: {list(df_pfas.columns)}")
print("\nQC level distribution:")
print(df_pfas["QC Level"].value_counts(dropna=False).to_string())
print("\nFirst 3 rows (DTXSID, name, SMILES, ToxCast):")
print(
    df_pfas[["DTXSID", "PREFERRED NAME", "SMILES", "# ToxCast Active", "Total Assays"]]
    .head(3)
    .to_string(index=False)
)

# Validate SMILES with RDKit and count Murcko scaffolds.
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")  # suppress per-mol parse warnings

valid_mask = []
scaffolds: set[str] = set()
for smi in df_pfas["SMILES"].fillna(""):
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        valid_mask.append(False)
        continue
    valid_mask.append(True)
    try:
        scaf = MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
        if scaf:
            scaffolds.add(scaf)
    except Exception:
        pass

n_valid = sum(valid_mask)
n_scaffolds = len(scaffolds)
print(f"\nRDKit-parseable SMILES: {n_valid:,} / {n_total:,}")
print(f"Distinct Murcko scaffolds: {n_scaffolds:,}")

report["pfasstruct"] = {
    "path": str(pfas_csv),
    "records": n_total,
    "with_smiles": int(n_with_smiles),
    "with_dtxsid": int(n_with_dtxsid),
    "rdkit_parseable": int(n_valid),
    "distinct_murcko_scaffolds": int(n_scaffolds),
    "with_toxcast_crosslink": int(n_toxcast_active),
    "qc_level_counts": df_pfas["QC Level"].value_counts(dropna=False).to_dict(),
}


# ---------------------------------------------------------------------------
# 2. Tox21 10K SDF library
# ---------------------------------------------------------------------------
section("Tox21 10K SDF")
tox_zip = DATA / "tox21_toxcast" / "tox21_10k_data_all.sdf.zip"
n_tox = 0
n_tox_parseable = 0
with zipfile.ZipFile(tox_zip) as zf:
    sdf_names = [n for n in zf.namelist() if n.lower().endswith(".sdf")]
    print(f"SDF files inside zip: {sdf_names}")
    for sdf_name in sdf_names:
        with zf.open(sdf_name) as raw:
            buf = io.BytesIO(raw.read())
        sup = Chem.ForwardSDMolSupplier(buf, removeHs=False)
        for mol in sup:
            n_tox += 1
            if mol is not None:
                n_tox_parseable += 1
print(f"records:               {n_tox:,}")
print(f"RDKit-parseable:       {n_tox_parseable:,}")

report["tox21"] = {
    "path": str(tox_zip),
    "records": n_tox,
    "rdkit_parseable": n_tox_parseable,
    "sdf_inside_zip": sdf_names,
}


# ---------------------------------------------------------------------------
# 3. GAMA CA PFAS — Table_03_FinalResults
# ---------------------------------------------------------------------------
section("GAMA CA PFAS Table_03_FinalResults")
gama_path = DATA / "gama_california" / "Table_03_FinalResults.txt"
df_gama = pd.read_csv(gama_path, sep="\t", low_memory=False)
print(f"rows:    {len(df_gama):,}")
print(f"columns: {list(df_gama.columns)[:15]}")
detect_col_candidates = [c for c in df_gama.columns if "DETECT" in c.upper() or "REPORT" in c.upper()]
print(f"detect-related columns: {detect_col_candidates}")
if "CHEMICAL" in df_gama.columns:
    chem_col = "CHEMICAL"
elif "CHEMICAL_NAME" in df_gama.columns:
    chem_col = "CHEMICAL_NAME"
else:
    chem_col = next((c for c in df_gama.columns if "CHEM" in c.upper()), None)
if chem_col:
    print(f"\nTop chemicals by row count ({chem_col}):")
    print(df_gama[chem_col].value_counts().head(10).to_string())

report["gama"] = {
    "path": str(gama_path),
    "rows": len(df_gama),
    "columns": list(df_gama.columns),
    "chem_column_used": chem_col,
}


# ---------------------------------------------------------------------------
# 4. invitroDB SQL gz — peek at first few KB to confirm schema
# ---------------------------------------------------------------------------
section("invitroDB v4.3 SQL gz (header peek)")
import gzip

invitro_path = DATA / "tox21_toxcast" / "invitrodb_v4_3.sql.gz"
n_lines_to_peek = 200
header_lines: list[str] = []
table_creates: list[str] = []
copy_blocks: list[str] = []
with gzip.open(invitro_path, "rt", encoding="utf-8", errors="replace") as f:
    for i, line in enumerate(f):
        if i >= 10000:  # peek first 10k lines (very small fraction of 16 GB)
            break
        if i < n_lines_to_peek:
            header_lines.append(line.rstrip())
        if line.startswith("CREATE TABLE"):
            table_creates.append(line.rstrip()[:120])
        if line.startswith("COPY "):
            copy_blocks.append(line.rstrip()[:120])

print(f"first {n_lines_to_peek} lines saved to outputs/invitrodb_header_peek.sql")
print(f"CREATE TABLE statements found in first 10k lines: {len(table_creates)}")
print("Examples:")
for t in table_creates[:10]:
    print(f"  {t}")
print(f"\nCOPY blocks found in first 10k lines: {len(copy_blocks)}")
for c in copy_blocks[:10]:
    print(f"  {c}")

(PROJECT_ROOT / "plan_b" / "outputs" / "invitrodb_header_peek.sql").write_text(
    "\n".join(header_lines), encoding="utf-8"
)

report["invitrodb"] = {
    "path": str(invitro_path),
    "size_bytes": invitro_path.stat().st_size,
    "create_tables_in_first_10k_lines": len(table_creates),
    "copy_blocks_in_first_10k_lines": len(copy_blocks),
    "create_table_examples": table_creates[:10],
    "copy_block_examples": copy_blocks[:10],
}


# ---------------------------------------------------------------------------
# Save consolidated JSON report
# ---------------------------------------------------------------------------
section("Writing consolidated JSON")
OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
print(f"wrote {OUT}")
print("\nSmoke test complete.")
