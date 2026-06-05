"""Compare PFAS-MolFormer (Stage-1+2) vs off-the-shelf MolFormer (Stage-2 only).

Both configs are otherwise identical (same Butina folds, same heads, same
hparams), so the only difference is whether the backbone went through
Stage-1 PFASSTRUCT pretraining.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"d:/PFas")
DA_DIR = ROOT / "plan_b/outputs/molformer_pfas_da_ft"
NO_DA_DIR = ROOT / "plan_b/outputs/molformer_no_da_ft"
OUT_MD = ROOT / "plan_b/outputs/ablation_da_vs_no_da.md"


def load_folds(d: Path) -> dict[int, dict]:
    out = {}
    for k in range(5):
        p = d / f"fold_{k}.json"
        if p.exists():
            out[k] = json.loads(p.read_text(encoding="utf-8"))
    return out


def fold_table(folds: dict[int, dict], label: str) -> pd.DataFrame:
    rows = []
    for k, d in sorted(folds.items()):
        rows.append({
            "config": label,
            "fold": k,
            "best_epoch": d["epoch"],
            "macro_auroc": d["metrics"]["macro_auroc"],
            "macro_auprc": d["metrics"]["macro_auprc"],
        })
    return pd.DataFrame(rows)


def main():
    da = load_folds(DA_DIR)
    no_da = load_folds(NO_DA_DIR)
    if len(da) != 5 or len(no_da) != 5:
        print(f"Missing folds: DA={list(da)}, NO_DA={list(no_da)}")
        return

    da_tab = fold_table(da, "PFAS-MolFormer (Stage-1 + Stage-2)")
    no_da_tab = fold_table(no_da, "off-the-shelf MolFormer (Stage-2 only)")
    combined = pd.concat([da_tab, no_da_tab], ignore_index=True)

    da_mean = da_tab["macro_auroc"].mean()
    da_std  = da_tab["macro_auroc"].std()
    nd_mean = no_da_tab["macro_auroc"].mean()
    nd_std  = no_da_tab["macro_auroc"].std()
    delta = da_mean - nd_mean

    da_auprc_mean = da_tab["macro_auprc"].mean()
    da_auprc_std  = da_tab["macro_auprc"].std()
    nd_auprc_mean = no_da_tab["macro_auprc"].mean()
    nd_auprc_std  = no_da_tab["macro_auprc"].std()

    # Per-endpoint head-to-head: average across folds
    ep_ids = da[0]["endpoint_ids"]
    da_mat = np.array([d["metrics"]["per_endpoint_auroc"] for d in da.values()])
    nd_mat = np.array([d["metrics"]["per_endpoint_auroc"] for d in no_da.values()])
    da_per = np.nanmean(da_mat, axis=0)
    nd_per = np.nanmean(nd_mat, axis=0)
    delta_per = da_per - nd_per

    n_da_wins = int((delta_per > 0).sum())
    n_nd_wins = int((delta_per < 0).sum())
    n_ties = int((delta_per == 0).sum())

    # Paired t-test (folds as paired observations)
    from scipy.stats import ttest_rel, wilcoxon
    t_stat, t_p = ttest_rel(da_tab["macro_auroc"], no_da_tab["macro_auroc"])
    try:
        w_stat, w_p = wilcoxon(da_tab["macro_auroc"], no_da_tab["macro_auroc"])
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")

    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# Ablation — does Stage-1 PFASSTRUCT pretraining help?\n\n")
        f.write("Two identical Stage-2 multi-task fine-tunes (same Butina "
                "folds, same heads, same hparams) differing only in whether "
                "the backbone went through 30 epochs of MLM pretraining on "
                "PFASSTRUCT V6 (Stage-1) before fine-tuning.\n\n")

        f.write("## Macro AUROC (5-fold mean ± std)\n\n")
        f.write("| Config | Macro AUROC | Macro AUPRC |\n|---|---|---|\n")
        f.write(f"| PFAS-MolFormer (Stage-1 + Stage-2) | "
                f"{da_mean:.4f} ± {da_std:.4f} | "
                f"{da_auprc_mean:.4f} ± {da_auprc_std:.4f} |\n")
        f.write(f"| off-the-shelf MolFormer (Stage-2 only) | "
                f"{nd_mean:.4f} ± {nd_std:.4f} | "
                f"{nd_auprc_mean:.4f} ± {nd_auprc_std:.4f} |\n")
        f.write(f"| **Δ (Stage-1 effect)** | **{delta:+.4f}** | "
                f"**{da_auprc_mean - nd_auprc_mean:+.4f}** |\n\n")

        f.write("## Per-fold breakdown\n\n")
        pivot = combined.pivot_table(index="fold", columns="config",
                                      values="macro_auroc")
        pivot["Δ (DA − no-DA)"] = (
            pivot.get("PFAS-MolFormer (Stage-1 + Stage-2)")
            - pivot.get("off-the-shelf MolFormer (Stage-2 only)")
        )
        f.write(pivot.round(4).to_markdown())
        f.write("\n\n")

        f.write("## Statistical tests (folds as paired obs)\n\n")
        f.write(f"- Paired t-test:    t = {t_stat:+.4f}, p = {t_p:.4f}\n")
        f.write(f"- Wilcoxon signed-rank: W = {w_stat}, p = {w_p:.4f}\n\n")

        f.write("## Per-endpoint head-to-head (avg across 5 folds)\n\n")
        f.write(f"- Endpoints where Stage-1 helps: **{n_da_wins} / "
                f"{len(ep_ids)}**\n")
        f.write(f"- Endpoints where off-the-shelf wins: **{n_nd_wins} / "
                f"{len(ep_ids)}**\n")
        f.write(f"- Ties: {n_ties}\n")
        f.write(f"- Mean per-endpoint Δ: {delta_per[~np.isnan(delta_per)].mean():+.4f}\n\n")

        # Top 10 endpoints where DA helps and where DA hurts
        per_df = pd.DataFrame({
            "endpoint_id": ep_ids,
            "da_auroc": da_per,
            "no_da_auroc": nd_per,
            "delta": delta_per,
        }).dropna()
        f.write("### Top 10 endpoints where Stage-1 PFASSTRUCT *helps*\n\n")
        f.write(per_df.sort_values("delta", ascending=False).head(10)
                       .to_markdown(index=False, floatfmt=".4f"))
        f.write("\n\n### Top 10 endpoints where Stage-1 *hurts*\n\n")
        f.write(per_df.sort_values("delta").head(10)
                       .to_markdown(index=False, floatfmt=".4f"))
        f.write("\n\n## Interpretation\n\n")
        if delta > 0.01:
            f.write(f"Stage-1 PFASSTRUCT pretraining contributes "
                    f"**+{delta:.3f} macro AUROC** beyond the off-the-shelf "
                    "MolFormer + multi-task heads alone. This is the "
                    "**positive ablation** — the headline narrative survives.\n")
        elif delta < -0.01:
            f.write(f"Stage-1 PFASSTRUCT pretraining **HURTS** by "
                    f"**{delta:.3f} macro AUROC** vs off-the-shelf MolFormer "
                    "with the same multi-task heads. This is a **negative "
                    "ablation** — the headline narrative changes from "
                    "'PFAS-domain-adapted foundation model wins' to "
                    "'multi-task transfer is what wins; foundation-model "
                    "domain adaptation on a small narrow corpus hurts'.\n\n"
                    "This is itself publishable, but the paper now needs to "
                    "explain *why* off-the-shelf wins (probable hypotheses: "
                    "(i) MolFormer's 1.1B-SMILES pretraining already covers "
                    "PFAS chemistry well enough that 30 epochs on 11k PFAS "
                    "actively *erodes* its broader chemical knowledge; "
                    "(ii) the narrow corpus narrows the representation; "
                    "(iii) the LR schedule for Stage-1 needs to be much "
                    "smaller).\n")
        else:
            f.write(f"Stage-1 contributes only **{delta:+.3f}** macro "
                    "AUROC — within fold-to-fold noise. The headline becomes "
                    "'multi-task transfer drives the win; Stage-1 domain "
                    "adaptation neither helps nor hurts.'\n")

    print(f"wrote {OUT_MD}")
    print(f"\nDA  5-fold mean macro AUROC: {da_mean:.4f} ± {da_std:.4f}")
    print(f"no-DA 5-fold mean macro AUROC: {nd_mean:.4f} ± {nd_std:.4f}")
    print(f"Stage-1 effect: {delta:+.4f}  (paired t p={t_p:.4f}, Wilcoxon p={w_p:.4f})")
    print(f"Per-endpoint: DA wins {n_da_wins}, no-DA wins {n_nd_wins}, ties {n_ties}")


if __name__ == "__main__":
    main()
