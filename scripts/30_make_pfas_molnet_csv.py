"""Task 30 — export the PFAS 156-endpoint multi-task matrix in MoleculeNet
CSV format, so the unified matched-2x2 harness (script 26) can run the PFAS
*headline* factorial on any backbone (MolFormer, ChemBERTa-2) through one
identical code path.

This lets item #7 (PFAS headline 2x2 on a 2nd backbone) reuse exactly the
same recipe/eval used for the MoleculeNet generalization, so the MolFormer-vs-
ChemBERTa interaction comparison is same-code apples-to-apples.

Output: datasets/moleculenet/pfas.csv.gz  (columns: smiles + 156 aeid_* tasks,
        binary 0/1, blank = unlabelled)
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUT = PROJECT / "datasets/moleculenet/pfas.csv.gz"


def main():
    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT)
    out = pd.DataFrame({"smiles": df["smiles"].astype(str)})
    Y = df[endpoint_ids].to_numpy().astype(float)  # -1 = unlabelled
    Y = np.where(Y < 0, np.nan, Y)                  # blank out missing
    for j, ep in enumerate(endpoint_ids):
        out[ep] = Y[:, j]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(OUT, index=False, compression="gzip")
    n_lab = int(np.isfinite(Y).sum())
    print(f"wrote {OUT}", flush=True)
    print(f"  {len(out)} PFAS x {len(endpoint_ids)} endpoints, "
          f"{n_lab:,} labelled (mol,endpoint) pairs "
          f"({100*n_lab/Y.size:.1f}% density)", flush=True)


if __name__ == "__main__":
    main()
