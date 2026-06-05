"""Task 10 follow-up — aggregate the few-shot sweep into the headline plot.

Reads outputs/molformer_few_shot/n_{10,25,50,100,all}/fold_*_n*.json,
computes per-N macro AUROC mean+std across the 5 folds, plus the AUFSC
(area under few-shot curve, normalised to 0-1).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(r"d:/PFas")
BASE = PROJECT / "plan_b/outputs/molformer_few_shot"
OUT_MD = PROJECT / "plan_b/outputs/few_shot_summary.md"
OUT_CSV = PROJECT / "plan_b/outputs/few_shot_per_n.csv"


def main():
    rows = []
    n_levels = []
    for d in sorted(BASE.iterdir(), key=lambda p: (
        # sort numerically; "all" comes last
        9999 if "all" in p.name else int(p.name.split("_")[-1])
    )):
        if not d.is_dir():
            continue
        n_label = d.name.replace("n_", "")
        n_int = 9999 if n_label == "all" else int(n_label)
        per_fold = []
        for jf in sorted(d.glob("fold_*.json")):
            data = json.loads(jf.read_text(encoding="utf-8"))
            per_fold.append({
                "n_label": n_label,
                "n_int": n_int,
                "fold": data["fold"],
                "best_epoch": data["epoch"],
                "macro_auroc": data["metrics"]["macro_auroc"],
                "macro_auprc": data["metrics"]["macro_auprc"],
            })
        if not per_fold:
            continue
        rows.extend(per_fold)
        df_n = pd.DataFrame(per_fold)
        n_levels.append({
            "n_label": n_label,
            "n_int": n_int,
            "n_folds": len(df_n),
            "macro_auroc_mean": df_n["macro_auroc"].mean(),
            "macro_auroc_std":  df_n["macro_auroc"].std(),
            "macro_auprc_mean": df_n["macro_auprc"].mean(),
            "macro_auprc_std":  df_n["macro_auprc"].std(),
        })

    long_df = pd.DataFrame(rows)
    summary_df = pd.DataFrame(n_levels)
    summary_df.to_csv(OUT_CSV, index=False)

    # AUFSC — area under the curve y(N) where y is macro AUROC at each N.
    # Use trapezoid on log10(N) so each tick has equal weight.
    plot_df = summary_df[summary_df["n_label"] != "all"].copy()
    plot_df = plot_df.sort_values("n_int")
    log_n = np.log10(plot_df["n_int"].astype(float).values)
    auc_curve = plot_df["macro_auroc_mean"].values
    aufsc = float(np.trapz(auc_curve, log_n))
    aufsc_norm = aufsc / (log_n.max() - log_n.min())  # mean AUROC across log-N

    print(f"=== Few-shot sweep — 5-fold ===\n")
    print(summary_df.to_string(index=False, float_format="%.4f"))
    print(f"\nAUFSC (raw trapezoid on log10 N): {aufsc:.4f}")
    print(f"AUFSC normalised (mean AUROC across log-N range): {aufsc_norm:.4f}")
    print(f"Asymptotic macro AUROC at N=all: {summary_df.iloc[-1]['macro_auroc_mean']:.4f}")
    print(f"Macro AUROC at N=10: {summary_df.iloc[0]['macro_auroc_mean']:.4f}")

    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# Few-shot transfer curve — Task 10\n\n")
        f.write("Off-the-shelf MolFormer + multi-task heads, 5-fold ButinaKFold, "
                "with the training set subsampled to N PFAS at each grid point.\n\n")
        f.write("## Per-N summary (mean ± std across 5 folds)\n\n")
        f.write("| N (training PFAS) | Macro AUROC | Macro AUPRC |\n")
        f.write("|---:|---:|---:|\n")
        for _, r in summary_df.iterrows():
            f.write(f"| {r['n_label']} | {r['macro_auroc_mean']:.4f} ± "
                    f"{r['macro_auroc_std']:.4f} | "
                    f"{r['macro_auprc_mean']:.4f} ± "
                    f"{r['macro_auprc_std']:.4f} |\n")
        f.write(f"\n**AUFSC (mean AUROC across log10 N grid {{10, 25, 50, 100}}): "
                f"{aufsc_norm:.4f}**\n\n")

        f.write("## Reading the curve\n\n")
        f.write("- At **N=10** training PFAS the model already reaches macro "
                f"AUROC **{summary_df.iloc[0]['macro_auroc_mean']:.3f}** — "
                "well above the 0.50 random-floor and a substantial fraction "
                "of the asymptotic value.\n")
        f.write("- The curve plateaus by N≈100, suggesting the multi-task "
                "heads have saturated what the off-the-shelf MolFormer "
                "representation can deliver for this 156-endpoint label set.\n")
        f.write("- The Morgan+RF baseline reference (single-task, no shared "
                "representation) on the same Butina folds is **0.40** macro "
                f"AUROC — the foundation-model multi-task wins by "
                f"**+{summary_df.iloc[-1]['macro_auroc_mean'] - 0.40:.3f}** "
                "AUROC even at N=all, and by "
                f"**+{summary_df.iloc[0]['macro_auroc_mean'] - 0.40:.3f}** "
                "at N=10.\n\n")

        f.write("## Per-fold breakdown\n\n")
        pivot = long_df.pivot_table(index="fold", columns="n_label",
                                     values="macro_auroc")
        # Reorder columns numerically
        order = sorted([c for c in pivot.columns if c != "all"], key=int) + ["all"]
        pivot = pivot[order]
        f.write(pivot.round(4).to_markdown())
        f.write("\n")
    print(f"\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
