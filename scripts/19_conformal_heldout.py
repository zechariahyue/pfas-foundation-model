"""W4 fix — re-do conformal calibration with a TRUE holdout fold.

Earlier conformal (script 12) used cal = folds 0-2, test = folds 3-4.
But the cal mols *were* in the train fold of folds 3 and 4. A reviewer
will (correctly) note that the calibration scores are not fully
out-of-distribution.

Stricter design: use **only fold 4 as the conformal split**:
   cal = first 50% of fold 4's val set (by mol index)
   test = second 50% of fold 4's val set
This way every mol in cal AND test was held out of the training fold
that produced its prediction.

This is a much smaller sample (~21 mols cal, ~20 mols test) but it is
the honest conformal setup. The Mondrian-by-class quantile is computed
with a class-fallback when cal has <5 mols of a class.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(r"d:/PFas")
PREDS_DIR = PROJECT / "plan_b/outputs/molformer_no_da_ft"
OUT_MD = PROJECT / "plan_b/outputs/conformal_heldout.md"

ALPHA = 0.10
SEED = 42


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def class_quantile(scores, alpha):
    if len(scores) < 5:
        return 0.95
    n = len(scores)
    ql = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return float(np.quantile(scores, ql, method="higher"))


def main():
    fold = np.load(PREDS_DIR / "fold_4_predictions.npz", allow_pickle=True)
    logits = fold["logits"]
    labels = fold["labels"].astype(int)
    masks  = fold["label_mask"]
    val_idx = fold["val_idx"]
    ep_ids = [str(e) for e in fold["endpoint_ids"].tolist()]
    probs = sigmoid(logits)

    n_mols = len(val_idx)
    print(f"holdout-fold size: {n_mols} mols", flush=True)

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_mols)
    half = n_mols // 2
    cal_mols = np.sort(perm[:half])
    test_mols = np.sort(perm[half:])
    print(f"  cal mols: {len(cal_mols)}, test mols: {len(test_mols)}", flush=True)

    rows = []
    n_evaluated = 0
    n_total = len(ep_ids)
    for k, ep in enumerate(ep_ids):
        cal_y = labels[cal_mols, k]
        cal_m = masks[cal_mols, k] > 0
        test_y = labels[test_mols, k]
        test_m = masks[test_mols, k] > 0

        n_cal_pos = int(((cal_y == 1) & cal_m).sum())
        n_cal_neg = int(((cal_y == 0) & cal_m).sum())
        if cal_m.sum() < 5 or test_m.sum() < 3:
            continue

        cal_p1 = probs[cal_mols, k][cal_m]
        cal_y_sub = cal_y[cal_m]
        cal_p0 = 1.0 - cal_p1

        scores_pos = 1.0 - cal_p1[cal_y_sub == 1]
        scores_neg = 1.0 - cal_p0[cal_y_sub == 0]
        q_pos = class_quantile(scores_pos, ALPHA)
        q_neg = class_quantile(scores_neg, ALPHA)

        test_p1 = probs[test_mols, k][test_m]
        test_p0 = 1.0 - test_p1
        test_y_sub = test_y[test_m]
        include_0 = (1.0 - test_p0) <= q_neg
        include_1 = (1.0 - test_p1) <= q_pos
        set_size = include_0.astype(int) + include_1.astype(int)
        empty = set_size == 0
        if empty.any():
            argmax = (test_p1 >= 0.5).astype(int)
            include_0[empty] = (argmax[empty] == 0)
            include_1[empty] = (argmax[empty] == 1)
            set_size = include_0.astype(int) + include_1.astype(int)
        contains_truth = np.where(test_y_sub == 1, include_1, include_0)
        coverage = float(contains_truth.mean())
        avg_set = float(set_size.mean())
        frac_single = float((set_size == 1).mean())
        cov_pos = float(contains_truth[test_y_sub == 1].mean()) \
            if (test_y_sub == 1).any() else float("nan")
        cov_neg = float(contains_truth[test_y_sub == 0].mean()) \
            if (test_y_sub == 0).any() else float("nan")
        rows.append({
            "endpoint_id": ep,
            "n_cal": int(cal_m.sum()), "n_test": int(test_m.sum()),
            "n_cal_pos": n_cal_pos, "n_cal_neg": n_cal_neg,
            "q_pos": q_pos, "q_neg": q_neg,
            "marginal_coverage": coverage,
            "cov_positive": cov_pos, "cov_negative": cov_neg,
            "avg_set_size": avg_set,
            "frac_singleton": frac_single,
        })
        n_evaluated += 1

    df = pd.DataFrame(rows)
    print(f"endpoints evaluated: {n_evaluated} / {n_total}", flush=True)

    mc = df["marginal_coverage"].mean(); mcstd = df["marginal_coverage"].std()
    cp = df["cov_positive"].mean()
    cn = df["cov_negative"].mean()
    ss = df["avg_set_size"].mean()
    fs = df["frac_singleton"].mean()
    print(f"marginal coverage:        {mc:.4f} +/- {mcstd:.4f}")
    print(f"positive-class coverage:  {cp:.4f}")
    print(f"negative-class coverage:  {cn:.4f}")
    print(f"avg set size:             {ss:.4f}")
    print(f"fraction singleton:       {fs:.4f}")

    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# W4 fix — conformal calibration on a TRUE holdout fold\n\n")
        f.write("Stricter design vs the earlier `conformal_calibration.md`: only "
                "fold 4's val mols are used (none of them appeared in fold 4's "
                "training fold). The fold-4 val set (n=41) is split 50/50 into "
                "a calibration half and a test half; this is the proper "
                "split-conformal setup.\n\n")
        f.write(f"Sample is small ({len(cal_mols)} cal mols, "
                f"{len(test_mols)} test mols), so per-endpoint coverage has "
                "more variance, but the protocol is the honest one.\n\n")
        f.write("## Aggregate (target marginal coverage 0.90)\n\n")
        f.write(f"- Endpoints evaluated: **{n_evaluated} / {n_total}**\n")
        f.write(f"- Marginal coverage (mean ± std): **{mc:.4f} ± {mcstd:.4f}**\n")
        f.write(f"- Positive-class coverage: **{cp:.4f}**\n")
        f.write(f"- Negative-class coverage: **{cn:.4f}**\n")
        f.write(f"- Average set size: **{ss:.4f}**\n")
        f.write(f"- Fraction singleton: **{fs:.4f}**\n\n")
        f.write("## Comparison vs the recycled-folds variant\n\n")
        f.write("| | Recycled-folds (cal=0-2, test=3-4) | True holdout (cal/test inside fold 4) |\n")
        f.write("|---|---|---|\n")
        f.write(f"| Marginal coverage | 0.930 | **{mc:.3f}** |\n")
        f.write(f"| Positive-class coverage | 0.778 | **{cp:.3f}** |\n")
        f.write(f"| Negative-class coverage | 0.966 | **{cn:.3f}** |\n")
        f.write(f"| Average set size | 1.561 | **{ss:.3f}** |\n")
        f.write(f"| Fraction singleton | 0.439 | **{fs:.3f}** |\n\n")
        f.write("## Interpretation\n\n")
        f.write("If the true-holdout numbers are close to the recycled-folds "
                "numbers, the original conformal claim is robust. If they "
                "diverge substantially, the original Mondrian quantile was "
                "leaking and the headline coverage should be revised.\n")
    print(f"\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
