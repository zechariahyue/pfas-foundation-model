"""Smoke-test the Morgan+RF baseline on a synthetic PFAS-shaped dataset.

We synthesize a toy regression task on the first ~500 PFASSTRUCT SMILES
where the label is a deterministic function of carbon-chain length, so a
Random Forest on Morgan FPs should clearly beat random (Spearman > 0.5).
This proves the scaffold splitter, fingerprinting, and persistence layer
are all wired correctly before we depend on harvested labels.

Run:
    python d:/PFas/plan_b/scripts/04_baseline_smoke_test.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.baselines import run_morgan_rf  # noqa: E402

RDLogger.DisableLog("rdApp.*")

PFAS_CSV = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"

print("Loading PFASSTRUCT subset ...", flush=True)
df_all = pd.read_csv(PFAS_CSV, low_memory=False)
df_all.columns = [c.replace("﻿", "") for c in df_all.columns]
if df_all["DTXSID"].iloc[0].startswith("http"):
    df_all["DTXSID"] = df_all["DTXSID"].str.rsplit("/", n=1).str[-1]


def carbon_count(smi: str) -> int | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    return sum(1 for atom in mol.GetAtoms() if atom.GetSymbol() == "C")


df_all = df_all.head(800).copy()
df_all["c_count"] = df_all["SMILES"].apply(carbon_count)
df_all = df_all.dropna(subset=["c_count"])

# Synthetic label: f(carbon count) + small Gaussian noise.
rng = np.random.default_rng(42)
df = pd.DataFrame({
    "dtxsid": df_all["DTXSID"].values,
    "smiles": df_all["SMILES"].values,
    "label": (df_all["c_count"].astype(float)
              + rng.normal(0.0, 0.5, size=len(df_all))).values,
    "label_kind": "regression",
})
print(f"Synthetic dataset: {len(df):,} rows, label = f(carbon count)", flush=True)

result = run_morgan_rf(df, endpoint_id="smoke_test_carbon_count", n_folds=5,
                       n_estimators=200, n_jobs=-1)
print("\nAggregate metrics:")
for k, v in result.aggregate.items():
    print(f"  {k}: {v:.4f}")

assert result.aggregate["spearman_mean"] > 0.5, (
    f"Spearman mean too low ({result.aggregate['spearman_mean']:.3f}) — "
    "baseline plumbing is broken."
)
print("\n[PASS] Smoke test passed. Baseline pipeline is wired correctly.")
