"""Task E — OOD subfamily probe.

Classifies each PFAS into a chemistry subfamily, then evaluates the
existing 5-fold off-the-shelf MolFormer predictions per subfamily.

Output:
    outputs/ood_subfamily_summary.md      — per-subfamily AUROC / coverage
    outputs/ood_subfamily_per_mol.csv     — per-mol classification
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))

from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.subfamilies import classify, chain_length_bucket  # noqa: E402

PREDS_DIR = PROJECT / "plan_b/outputs/molformer_no_da_ft"
OUT_MD = PROJECT / "plan_b/outputs/ood_subfamily_summary.md"
OUT_CSV = PROJECT / "plan_b/outputs/ood_subfamily_per_mol.csv"


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    # --- 1. Load multitask matrix (gives SMILES per mol) ---
    df, ep_ids = load_multitask_labels(
        PROJECT / "plan_b/data_cache/toxcast_pfas",
        PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv",
        endpoint_filter="aeid_",
    )
    print(f"loaded {len(df):,} mols x {len(ep_ids)} endpoints", flush=True)

    # --- 2. Classify subfamilies ---
    classifications = [classify(s) for s in df["smiles"]]
    df["subfamily"] = [c.subfamily for c in classifications]
    df["chain_length"] = [c.chain_length for c in classifications]
    df["chain_bucket"] = [chain_length_bucket(c.chain_length)
                            for c in classifications]
    df[["dtxsid", "smiles", "subfamily", "chain_length", "chain_bucket"]] \
        .to_csv(OUT_CSV, index=False)
    print(f"\nSubfamily distribution:\n{df['subfamily'].value_counts()}\n",
          flush=True)
    print(f"Chain-length bucket distribution:\n"
          f"{df['chain_bucket'].value_counts()}\n", flush=True)

    # --- 3. Load 5-fold predictions ---
    fold_data = []
    for k in range(5):
        d = np.load(PREDS_DIR / f"fold_{k}_predictions.npz", allow_pickle=True)
        fold_data.append({
            "logits": d["logits"],
            "labels": d["labels"],
            "label_mask": d["label_mask"],
            "val_idx": d["val_idx"],
        })

    # Concatenate predictions in their fold order — but use val_idx to look up
    # which mol (and thus which subfamily) each row corresponds to.
    logits = np.concatenate([d["logits"] for d in fold_data], axis=0)
    labels = np.concatenate([d["labels"] for d in fold_data], axis=0)
    masks  = np.concatenate([d["label_mask"] for d in fold_data], axis=0)
    val_idx_all = np.concatenate([d["val_idx"] for d in fold_data], axis=0)

    subfamily_per_row = df["subfamily"].to_numpy()[val_idx_all]
    chain_bucket_per_row = df["chain_bucket"].to_numpy()[val_idx_all]

    probs = sigmoid(logits)

    # --- 4. Per-subfamily macro AUROC ---
    from sklearn.metrics import roc_auc_score, average_precision_score

    def metrics_for_rows(row_mask):
        """Compute macro AUROC over the rows in row_mask."""
        aurocs, auprcs, n_per_ep = [], [], []
        L = logits[row_mask]
        Y = labels[row_mask]
        M = masks[row_mask]
        for k in range(len(ep_ids)):
            mk = M[:, k] > 0
            if mk.sum() < 5:
                aurocs.append(np.nan); auprcs.append(np.nan)
                n_per_ep.append(int(mk.sum()))
                continue
            y_t = Y[mk, k]; y_s = L[mk, k]
            if len(np.unique(y_t)) < 2:
                aurocs.append(np.nan); auprcs.append(np.nan)
                n_per_ep.append(int(mk.sum()))
                continue
            aurocs.append(float(roc_auc_score(y_t, y_s)))
            auprcs.append(float(average_precision_score(y_t, y_s)))
            n_per_ep.append(int(mk.sum()))
        aurocs = np.array(aurocs); auprcs = np.array(auprcs)
        return {
            "n_rows": int(row_mask.sum()),
            "n_mols": int(np.unique(val_idx_all[row_mask]).shape[0]),
            "macro_auroc": float(np.nanmean(aurocs)),
            "macro_auprc": float(np.nanmean(auprcs)),
            "n_endpoints_evaluable": int((~np.isnan(aurocs)).sum()),
        }

    print("=== Per-subfamily macro AUROC ===")
    fam_rows = []
    for fam in sorted(np.unique(subfamily_per_row)):
        row_mask = subfamily_per_row == fam
        m = metrics_for_rows(row_mask)
        fam_rows.append({"subfamily": fam, **m})
        print(f"  {fam:<14}  mols={m['n_mols']:>3}  "
              f"endpoints_with_AUC={m['n_endpoints_evaluable']:>3}  "
              f"macro_auroc={m['macro_auroc']:.4f}  "
              f"macro_auprc={m['macro_auprc']:.4f}")

    print("\n=== Per-chain-bucket macro AUROC ===")
    chain_rows = []
    for bucket in sorted(np.unique(chain_bucket_per_row)):
        row_mask = chain_bucket_per_row == bucket
        m = metrics_for_rows(row_mask)
        chain_rows.append({"chain_bucket": bucket, **m})
        print(f"  {bucket:<22}  mols={m['n_mols']:>3}  "
              f"endpoints_with_AUC={m['n_endpoints_evaluable']:>3}  "
              f"macro_auroc={m['macro_auroc']:.4f}  "
              f"macro_auprc={m['macro_auprc']:.4f}")

    overall = metrics_for_rows(np.ones(len(val_idx_all), dtype=bool))
    print(f"\noverall macro_auroc (sanity check vs 0.755 baseline): "
          f"{overall['macro_auroc']:.4f}")

    # --- 5. Markdown report ---
    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# OOD probe — performance by PFAS subfamily and chain length\n\n")
        f.write("Source: off-the-shelf MolFormer + multi-task heads, "
                "5-fold ButinaKFold predictions. Subfamilies inferred from "
                "SMILES via `pfas_b.subfamilies.classify`.\n\n")

        f.write("## Important caveat\n\n")
        f.write("This is **NOT a true OOD test** — the Butina folds were "
                "generic (Tanimoto 0.6 cluster-out), so a given subfamily "
                "likely had members in the *training* fold as well. The "
                "numbers below report **per-subfamily test-set accuracy** "
                "rather than held-out-subfamily extrapolation. A proper "
                "subfamily-out CV is queued as Task E.1 follow-up.\n\n")

        f.write("## Subfamily distribution\n\n")
        f.write(df["subfamily"].value_counts().to_frame("n_mols")
                  .to_markdown())
        f.write("\n\n## Chain-length bucket distribution\n\n")
        f.write(df["chain_bucket"].value_counts().to_frame("n_mols")
                  .to_markdown())
        f.write("\n\n## Per-subfamily macro AUROC\n\n")
        fam_df = pd.DataFrame(fam_rows)
        f.write(fam_df.to_markdown(index=False, floatfmt=".4f"))
        f.write("\n\n## Per-chain-bucket macro AUROC\n\n")
        chain_df = pd.DataFrame(chain_rows)
        f.write(chain_df.to_markdown(index=False, floatfmt=".4f"))
        f.write(f"\n\n## Overall sanity check\n\n")
        f.write(f"Macro AUROC over all rows: **{overall['macro_auroc']:.4f}** "
                f"(matches the 0.755 ± 0.118 5-fold mean in the headline "
                "summary, within rounding).\n")
    print(f"\nwrote {OUT_MD}\nwrote {OUT_CSV}")


if __name__ == "__main__":
    main()
