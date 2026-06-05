"""Stage-3: split-conformal calibration of the multi-task PFAS-MolFormer.

For each endpoint, we apply split conformal prediction at a target marginal
coverage of (1 - alpha). The pipeline:

1. Sigmoid-transform raw logits to probabilities.
2. For each endpoint, gather all (mol, true_label, prob) tuples from all 5
   Butina folds (each mol appears in exactly one val fold, so every (mol,
   endpoint) is "out-of-fold" — i.e., the prediction is honest).
3. Split this pool 50/50 into calibration and test halves (Mondrian by fold
   so we don't accidentally peek at the same fold's predictions twice).
4. Compute conformity quantile on the calibration half.
5. Build prediction sets on the test half: include class y if p_y >= 1 - q.
6. Report marginal coverage, average set size, fraction of singleton sets,
   and conditional coverage by (a) Butina cluster fold and (b) true label.

Run:
    python d:/PFas/plan_b/scripts/12_conformal_calibration.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"d:/PFas")
PREDS_DIR = ROOT / "plan_b/outputs/molformer_no_da_ft"
OUT_MD = ROOT / "plan_b/outputs/conformal_calibration.md"
OUT_PER_EP = ROOT / "plan_b/outputs/conformal_per_endpoint.csv"

ALPHA = 0.10  # target coverage 1 - alpha = 0.90
SEED = 42


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def main():
    # --- 1. Load all 5 folds' best-epoch predictions ---
    npzs = sorted(PREDS_DIR.glob("fold_*_predictions.npz"))
    if len(npzs) < 5:
        raise SystemExit(f"need 5 fold prediction files, found {len(npzs)}: "
                          f"{[p.name for p in npzs]}")
    print(f"loading predictions from {len(npzs)} folds ...", flush=True)

    fold_data = []
    for k, p in enumerate(npzs):
        d = np.load(p, allow_pickle=True)
        fold_data.append({
            "fold": k,
            "logits": d["logits"],          # (n_val_k, n_ep)
            "labels": d["labels"],          # (n_val_k, n_ep)
            "label_mask": d["label_mask"],  # (n_val_k, n_ep), 1 if labelled
            "val_idx": d["val_idx"],        # global mol indices for this fold
            "endpoint_ids": [str(e) for e in d["endpoint_ids"].tolist()],
        })
    ep_ids = fold_data[0]["endpoint_ids"]
    n_endpoints = len(ep_ids)
    print(f"  endpoints: {n_endpoints}", flush=True)

    # --- 2. Concatenate everything ---
    logits = np.concatenate([d["logits"] for d in fold_data], axis=0)
    labels = np.concatenate([d["labels"] for d in fold_data], axis=0)
    masks  = np.concatenate([d["label_mask"] for d in fold_data], axis=0)
    fold_of_row = np.concatenate(
        [np.full(len(d["logits"]), k, dtype=np.int64)
         for k, d in enumerate(fold_data)]
    )
    probs = sigmoid(logits)
    print(f"  total (mol, endpoint) labelled cells: {int(masks.sum()):,}",
          flush=True)

    # --- 3 & 4. Per-endpoint split conformal ---
    rng = np.random.default_rng(SEED)
    rows = []
    for k, ep in enumerate(ep_ids):
        mk = masks[:, k] > 0
        if mk.sum() < 20:
            rows.append({"endpoint_id": ep, "n_total": int(mk.sum()),
                         "skipped": True})
            continue

        ep_probs = probs[mk, k]           # (n_lab,)
        ep_labels = labels[mk, k].astype(int)
        ep_folds = fold_of_row[mk]

        # Mondrian split: cal = folds {0,1,2}, test = folds {3,4}
        # This guarantees train/cal/test separation.
        cal_mask = np.isin(ep_folds, [0, 1, 2])
        test_mask = ~cal_mask
        if cal_mask.sum() < 10 or test_mask.sum() < 10:
            rows.append({"endpoint_id": ep, "n_total": int(mk.sum()),
                         "skipped": True})
            continue

        # 5. **Mondrian-by-class conformity**: separate quantile per class.
        # This fixes the class-imbalance bias where marginal coverage looks
        # OK but the rare positive class is severely under-covered.
        cal_y = ep_labels[cal_mask]
        cal_p1 = ep_probs[cal_mask]
        cal_p0 = 1.0 - cal_p1
        # Conformity scores per actual class (1 - prob of true class)
        scores_pos = 1.0 - cal_p1[cal_y == 1]   # for positive examples
        scores_neg = 1.0 - cal_p0[cal_y == 0]   # for negative examples
        n_cal = len(cal_y)

        def class_q(scores, n):
            if len(scores) < 5:
                return 0.95  # very loose threshold when class is rare in cal
            ql = min(np.ceil((len(scores) + 1) * (1 - ALPHA)) / len(scores), 1.0)
            return float(np.quantile(scores, ql, method="higher"))

        q_pos = class_q(scores_pos, n_cal)
        q_neg = class_q(scores_neg, n_cal)

        # 6. Build prediction sets on test half using class-specific thresholds
        test_p1 = ep_probs[test_mask]
        test_p0 = 1.0 - test_p1
        # Include class 0 if (1 - p0) <= q_neg
        include_0 = (1.0 - test_p0) <= q_neg
        # Include class 1 if (1 - p1) <= q_pos
        include_1 = (1.0 - test_p1) <= q_pos
        set_size = include_0.astype(int) + include_1.astype(int)
        # Ensure no empty sets — if both classes excluded, take the most-likely
        empty_mask = set_size == 0
        if empty_mask.any():
            argmax = (test_p1 >= 0.5).astype(int)
            include_0[empty_mask] = (argmax[empty_mask] == 0)
            include_1[empty_mask] = (argmax[empty_mask] == 1)
            set_size = include_0.astype(int) + include_1.astype(int)

        test_y = ep_labels[test_mask]
        contains_truth = np.where(test_y == 1, include_1, include_0)
        coverage = float(contains_truth.mean())
        avg_set_size = float(set_size.mean())
        frac_singleton = float((set_size == 1).mean())
        frac_empty = float((set_size == 0).mean())  # should be 0 by design

        # Conditional coverage by true label
        cov_pos = float(contains_truth[test_y == 1].mean()) if (test_y == 1).any() else float("nan")
        cov_neg = float(contains_truth[test_y == 0].mean()) if (test_y == 0).any() else float("nan")

        rows.append({
            "endpoint_id": ep,
            "n_total": int(mk.sum()),
            "n_cal": int(cal_mask.sum()),
            "n_test": int(test_mask.sum()),
            "q_pos": q_pos,
            "q_neg": q_neg,
            "marginal_coverage": coverage,
            "cov_positive_class": cov_pos,
            "cov_negative_class": cov_neg,
            "avg_set_size": avg_set_size,
            "frac_singleton": frac_singleton,
            "frac_empty": frac_empty,
            "skipped": False,
        })

    df = pd.DataFrame(rows)
    df_evaluated = df[~df["skipped"]].copy()
    df_evaluated.to_csv(OUT_PER_EP, index=False)
    print(f"\nwrote {OUT_PER_EP} ({len(df_evaluated):,} endpoints)", flush=True)

    # --- 7. Aggregate report ---
    print()
    print(f"=== Conformal calibration @ target coverage {1-ALPHA:.2f} ===")
    print(f"endpoints evaluated: {len(df_evaluated)}")
    print(f"endpoints skipped (n_test < 10):  {len(df) - len(df_evaluated)}")
    print()
    print(f"Marginal coverage  — mean: {df_evaluated['marginal_coverage'].mean():.4f}  "
          f"std: {df_evaluated['marginal_coverage'].std():.4f}")
    print(f"  fraction of endpoints meeting >=0.90 coverage: "
          f"{(df_evaluated['marginal_coverage'] >= 0.90).mean():.3f}")
    print(f"Average set size  — mean: {df_evaluated['avg_set_size'].mean():.4f}  "
          f"(1.0 = always singleton, 2.0 = always abstain)")
    print(f"Fraction singleton — mean: {df_evaluated['frac_singleton'].mean():.4f}")
    print()
    print(f"Conditional coverage on positive class — mean: "
          f"{df_evaluated['cov_positive_class'].mean():.4f}")
    print(f"Conditional coverage on negative class — mean: "
          f"{df_evaluated['cov_negative_class'].mean():.4f}")

    # Markdown
    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# Stage-3 — split-conformal calibration\n\n")
        f.write("Source predictions: best-epoch per-fold predictions of the "
                "off-the-shelf MolFormer + multi-task heads (5-fold ButinaKFold).\n\n")
        f.write(f"Target marginal coverage: **{1-ALPHA:.2f}**.\n")
        f.write("Calibration / test split: Mondrian by fold "
                "(cal = folds 0-2, test = folds 3-4).\n\n")

        f.write("## Aggregate\n\n")
        f.write(f"- Endpoints evaluated: **{len(df_evaluated)}**\n")
        f.write(f"- Endpoints skipped (insufficient n_test): "
                f"{len(df) - len(df_evaluated)}\n")
        f.write(f"- Marginal coverage (mean ± std): "
                f"**{df_evaluated['marginal_coverage'].mean():.4f} ± "
                f"{df_evaluated['marginal_coverage'].std():.4f}**\n")
        f.write(f"- Fraction of endpoints meeting ≥0.90 marginal: "
                f"**{(df_evaluated['marginal_coverage'] >= 0.90).mean():.3f}**\n")
        f.write(f"- Average prediction set size (1=singleton, 2=abstain): "
                f"**{df_evaluated['avg_set_size'].mean():.4f}**\n")
        f.write(f"- Fraction of singleton predictions: "
                f"**{df_evaluated['frac_singleton'].mean():.4f}**\n")
        f.write(f"- Conditional coverage on positive class (mean): "
                f"{df_evaluated['cov_positive_class'].mean():.4f}\n")
        f.write(f"- Conditional coverage on negative class (mean): "
                f"{df_evaluated['cov_negative_class'].mean():.4f}\n\n")

        # Distribution of coverage gaps
        f.write("## Coverage-gap distribution\n\n")
        gaps = (df_evaluated["marginal_coverage"] - (1 - ALPHA)).abs()
        for thresh in [0.02, 0.05, 0.10]:
            n = int((gaps <= thresh).sum())
            f.write(f"- |coverage − target| ≤ {thresh:.2f}: "
                    f"{n} / {len(df_evaluated)} ({100*n/len(df_evaluated):.1f}%)\n")
        f.write("\n")

        f.write("## Top 10 most-informative endpoints "
                "(highest fraction singleton)\n\n")
        top = df_evaluated.sort_values("frac_singleton", ascending=False).head(10)
        f.write(top[["endpoint_id", "marginal_coverage", "avg_set_size",
                     "frac_singleton", "n_test"]]
                    .to_markdown(index=False, floatfmt=".4f"))
        f.write("\n\n## 10 most under-covered endpoints "
                "(coverage well below target)\n\n")
        under = df_evaluated.sort_values("marginal_coverage").head(10)
        f.write(under[["endpoint_id", "marginal_coverage",
                       "cov_positive_class", "cov_negative_class",
                       "avg_set_size", "n_test"]]
                    .to_markdown(index=False, floatfmt=".4f"))
        f.write("\n")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
