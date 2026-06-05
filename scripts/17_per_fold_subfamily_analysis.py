"""W3 fix — diagnose why fold 3 underperforms (0.59 vs 0.83 mean of others).

Reports per-fold:
  - Subfamily composition of the val set
  - Per-fold macro AUROC by subfamily (when subfamily has >=3 val mols)
  - Whether any subfamily-fold combination is responsible for the outlier
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))

from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.subfamilies import classify  # noqa: E402

PREDS_DIR = PROJECT / "plan_b/outputs/molformer_no_da_ft"
OUT_MD = PROJECT / "plan_b/outputs/per_fold_subfamily_analysis.md"


def main():
    df, ep_ids = load_multitask_labels(
        PROJECT / "plan_b/data_cache/toxcast_pfas",
        PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv",
        endpoint_filter="aeid_",
    )
    df["subfamily"] = [classify(s).subfamily for s in df["smiles"]]
    print(f"loaded {len(df):,} mols", flush=True)

    # Load per-fold val_idx
    fold_data = []
    for k in range(5):
        d = np.load(PREDS_DIR / f"fold_{k}_predictions.npz", allow_pickle=True)
        fold_data.append({
            "k": k,
            "val_idx": d["val_idx"].astype(int),
            "logits": d["logits"],
            "labels": d["labels"],
            "label_mask": d["label_mask"],
        })

    # Per-fold subfamily breakdown
    print("\n=== Per-fold subfamily composition (val set) ===")
    composition_rows = []
    for fd in fold_data:
        vsub = df.iloc[fd["val_idx"]]["subfamily"]
        vc = vsub.value_counts().reindex(
            ["PFCA", "PFSA", "PFECA", "PFESA", "FOSA_FOSE",
             "FTOH", "FTSA", "UVCB_PROFLUO", "OTHER"], fill_value=0
        )
        composition_rows.append({"fold": fd["k"], "n_val": len(fd["val_idx"]),
                                  **vc.to_dict()})
    comp_df = pd.DataFrame(composition_rows)
    print(comp_df.to_string(index=False))

    # Per-fold per-subfamily macro AUROC
    from sklearn.metrics import roc_auc_score
    print("\n=== Per-fold per-subfamily macro AUROC (subfamilies with n>=3 in val) ===")
    sub_auroc_rows = []
    for fd in fold_data:
        L = fd["logits"]
        Y = fd["labels"]
        M = fd["label_mask"]
        vsub = df.iloc[fd["val_idx"]]["subfamily"].to_numpy()
        for fam in np.unique(vsub):
            row_mask = vsub == fam
            if row_mask.sum() < 3:
                continue
            aurocs = []
            for k in range(len(ep_ids)):
                mk = (M[row_mask, k] > 0)
                if mk.sum() < 3:
                    continue
                y_t = Y[row_mask, k][mk]
                y_s = L[row_mask, k][mk]
                if len(np.unique(y_t)) < 2:
                    continue
                aurocs.append(roc_auc_score(y_t, y_s))
            sub_auroc_rows.append({
                "fold": fd["k"], "subfamily": fam,
                "n_val_mols": int(row_mask.sum()),
                "endpoints_evaluable": len(aurocs),
                "macro_auroc": float(np.nanmean(aurocs)) if aurocs else float("nan"),
            })
    sub_df = pd.DataFrame(sub_auroc_rows)
    pivot = sub_df.pivot_table(index="subfamily", columns="fold",
                                 values="macro_auroc")
    print(pivot.round(3).to_string())

    # Save the markdown
    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# W3 fix — per-fold subfamily distribution and per-fold AUROC\n\n")
        f.write("Goal: explain why fold 3 underperforms (macro AUROC 0.59 vs "
                "mean 0.83 across folds 0,1,2,4).\n\n")
        f.write("## Per-fold subfamily composition (val set)\n\n")
        f.write(comp_df.to_markdown(index=False))
        f.write("\n\n## Per-fold per-subfamily macro AUROC\n\n")
        f.write("(subfamilies with at least 3 val mols)\n\n")
        f.write(pivot.round(3).to_markdown())
        f.write("\n\n## Per-fold overall macro AUROC (sanity check)\n\n")
        per_fold_overall = (
            sub_df.groupby("fold")["macro_auroc"]
                  .mean()
                  .reset_index()
                  .rename(columns={"macro_auroc": "weighted-mean across subfamilies"})
        )
        f.write(per_fold_overall.round(4).to_markdown(index=False))
        f.write("\n\n## Interpretation\n\n")
        # Identify the worst subfamily x fold
        worst = sub_df.sort_values("macro_auroc").head(5)
        f.write("The 5 worst (fold × subfamily) cells:\n\n")
        f.write(worst.to_markdown(index=False, floatfmt=".3f"))
        f.write("\n")
    print(f"\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
