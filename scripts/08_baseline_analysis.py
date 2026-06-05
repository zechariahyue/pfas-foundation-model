"""Task 6 follow-up — analyse the Morgan+RF leaderboard.

Reads every JSON in outputs/baseline_morgan_rf/, joins with the endpoint
metadata in outputs/toxcast_pfas_endpoints.csv, and produces:

    outputs/baseline_morgan_rf_leaderboard.md    — readable leaderboard
    outputs/baseline_morgan_rf_difficulty.csv    — per-endpoint difficulty score

The "difficulty score" tags each endpoint as:
    easy        — Morgan+RF AUROC mean >= 0.80
    moderate    — 0.65 <= AUROC < 0.80
    hard        — 0.50 <= AUROC < 0.65   <-- where MolFormer most matters
    degenerate  — AUROC < 0.50 or NaN folds majority   <-- evaluation broken

Run:
    python d:/PFas/plan_b/scripts/08_baseline_analysis.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"d:/PFas")
DIR_JSON = ROOT / "plan_b/outputs/baseline_morgan_rf"
COV_CSV = ROOT / "plan_b/outputs/toxcast_pfas_endpoints.csv"
OUT_MD = ROOT / "plan_b/outputs/baseline_morgan_rf_leaderboard.md"
OUT_DIFFICULTY = ROOT / "plan_b/outputs/baseline_morgan_rf_difficulty.csv"


def difficulty(auroc_mean: float, nan_folds: int, n_folds: int) -> str:
    if not np.isfinite(auroc_mean) or nan_folds >= n_folds // 2:
        return "degenerate"
    if auroc_mean >= 0.80:
        return "easy"
    if auroc_mean >= 0.65:
        return "moderate"
    if auroc_mean >= 0.50:
        return "hard"
    return "degenerate"


def main():
    rows = []
    for j in DIR_JSON.glob("aeid_*.json"):
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
            agg = d["aggregate"]
            per_fold = d["per_fold"]
            n_folds = len(per_fold)
            nan_folds = sum(
                1 for f in per_fold
                if (f.get("auroc") is not None and not np.isfinite(f["auroc"]))
                or f.get("auroc") is None
            )
            rows.append({
                "endpoint_id": d["endpoint_id"],
                "n_total": d["n_total"],
                "auroc_mean": agg.get("auroc_mean"),
                "auroc_std": agg.get("auroc_std"),
                "auprc_mean": agg.get("auprc_mean"),
                "auprc_std": agg.get("auprc_std"),
                "nan_folds": nan_folds,
                "n_folds": n_folds,
            })
        except Exception as e:
            print(f"failed to parse {j}: {e}", file=sys.stderr)

    if not rows:
        print("No baseline JSON files found yet.", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(rows)
    df["aeid"] = df["endpoint_id"].str.replace("aeid_", "").astype(int)
    df["difficulty"] = df.apply(
        lambda r: difficulty(r["auroc_mean"], r["nan_folds"], r["n_folds"]),
        axis=1,
    )

    # Join with metadata
    cov = pd.read_csv(COV_CSV)
    df = df.merge(
        cov[["aeid", "n_pfas", "n_active", "assay_name",
             "assay_component_endpoint_name", "organism", "tissue"]],
        on="aeid", how="left",
    )

    df = df.sort_values("auroc_mean", ascending=False, na_position="last")
    df.to_csv(OUT_DIFFICULTY, index=False)
    print(f"wrote {OUT_DIFFICULTY} ({len(df):,} endpoints)")

    # Build readable markdown
    counts = df["difficulty"].value_counts().to_dict()
    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# Morgan+RF baseline leaderboard\n\n")
        f.write(f"Endpoints scored: **{len(df):,}**\n\n")
        f.write("## Difficulty bins\n\n")
        f.write("| Bin | Count | Definition |\n|---|---:|---|\n")
        for k in ("easy", "moderate", "hard", "degenerate"):
            f.write(f"| {k} | {counts.get(k, 0)} | "
                    f"{'AUROC>=0.80' if k=='easy' else ''}"
                    f"{'0.65<=AUROC<0.80' if k=='moderate' else ''}"
                    f"{'0.50<=AUROC<0.65 (where foundation model most matters)' if k=='hard' else ''}"
                    f"{'AUROC<0.50 or majority-NaN folds (eval broken)' if k=='degenerate' else ''}"
                    f" |\n")
        f.write("\n## Top 30 (easiest endpoints)\n\n")
        top = df.head(30)[["endpoint_id", "auroc_mean", "auroc_std", "n_total",
                            "n_active", "assay_name",
                            "assay_component_endpoint_name", "tissue"]]
        f.write(top.to_markdown(index=False, floatfmt=".3f"))
        f.write("\n\n## Bottom 30 (hardest endpoints — MolFormer's primary target)\n\n")
        # Filter to hard (not degenerate) and sort ascending
        hard = df[df["difficulty"] == "hard"].sort_values("auroc_mean")
        if len(hard) > 0:
            tail = hard.head(30)[["endpoint_id", "auroc_mean", "auroc_std",
                                   "n_total", "n_active", "assay_name",
                                   "assay_component_endpoint_name", "tissue"]]
            f.write(tail.to_markdown(index=False, floatfmt=".3f"))
            f.write("\n")
        else:
            f.write("(no endpoints in 'hard' bin yet)\n")
    print(f"wrote {OUT_MD}")
    print()
    print("Difficulty summary:")
    for k in ("easy", "moderate", "hard", "degenerate"):
        print(f"  {k:<12}: {counts.get(k, 0):>4}")


if __name__ == "__main__":
    main()
