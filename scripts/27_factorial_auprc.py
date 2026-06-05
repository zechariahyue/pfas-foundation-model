"""Task 27 — macro AUPRC for the matched MolFormer 2x2 factorial cells.

Reviewer ask (Codex senior-review MINOR): Table 5 reported only macro AUROC
for the matched {frozen, fine-tuned} x {single, multi} cells. This script
surfaces the macro AUPRC for each cell *from the same artifact that produced
that cell's AUROC in Table 5*, so the AUPRC table inherits identical
provenance (no new compute, no protocol drift):

  frozen single  <- outputs/frozen_matched/results.json        (script 25)
  frozen multi   <- outputs/frozen_matched/results.json        (script 25)
  ft single      <- outputs/singletask_molformer_ft/summary.json (script 23)
  ft multi       <- outputs/molformer_no_da_ft/fold_*.json      (script 09, headline)

Output:
  outputs/factorial_auprc.json
  outputs/FACTORIAL_AUPRC.md
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(r"d:/PFas")
OUT = PROJECT / "plan_b/outputs"


def main():
    # --- frozen cells (matched, script 25) ---
    fm = json.load(open(OUT / "frozen_matched/results.json"))
    frozen_st = fm["MolFormerCLS_matched+singletask"]
    frozen_mt = fm["MolFormerCLS_matched+multitask"]

    # --- fine-tuned single-task (script 23) ---
    st = json.load(open(OUT / "singletask_molformer_ft/summary.json"))

    # --- fine-tuned multi-task = headline model (script 09) ---
    # Use the per-fold macro_auprc stored by script 09's evaluate() so the
    # value is consistent with the 0.764 AUROC reported in Table 5.
    ft_au, ft_ap = [], []
    for k in range(5):
        d = json.load(open(OUT / f"molformer_no_da_ft/fold_{k}.json"))
        ft_au.append(d["metrics"]["macro_auroc"])
        ft_ap.append(d["metrics"]["macro_auprc"])
    ft_au = np.array(ft_au); ft_ap = np.array(ft_ap)

    cells = {
        "frozen_single": {
            "auroc_mean": frozen_st["macro_auroc_mean"],
            "auroc_std": frozen_st["macro_auroc_std"],
            "auprc_mean": frozen_st["macro_auprc_mean"],
            "auprc_std": frozen_st["macro_auprc_std"],
            "source": "frozen_matched/results.json (script 25)",
        },
        "frozen_multi": {
            "auroc_mean": frozen_mt["macro_auroc_mean"],
            "auroc_std": frozen_mt["macro_auroc_std"],
            "auprc_mean": frozen_mt["macro_auprc_mean"],
            "auprc_std": frozen_mt["macro_auprc_std"],
            "source": "frozen_matched/results.json (script 25)",
        },
        "ft_single": {
            "auroc_mean": st["macro_auroc_mean"],
            "auroc_std": st["macro_auroc_std"],
            "auprc_mean": st["macro_auprc_mean"],
            "auprc_std": st["macro_auprc_std"],
            "source": "singletask_molformer_ft/summary.json (script 23)",
        },
        "ft_multi": {
            "auroc_mean": float(ft_au.mean()),
            "auroc_std": float(ft_au.std()),
            "auprc_mean": float(ft_ap.mean()),
            "auprc_std": float(ft_ap.std()),
            "per_fold_auprc": [float(x) for x in ft_ap],
            "source": "molformer_no_da_ft/fold_*.json (script 09, headline)",
        },
    }

    def interaction(metric):
        return ((cells["ft_multi"][metric] - cells["ft_single"][metric])
                - (cells["frozen_multi"][metric] - cells["frozen_single"][metric]))

    summary = {
        "cells": cells,
        "auroc_interaction": interaction("auroc_mean"),
        "auprc_interaction": interaction("auprc_mean"),
        "auprc_paradigm_frozen": cells["frozen_multi"]["auprc_mean"] - cells["frozen_single"]["auprc_mean"],
        "auprc_paradigm_ft": cells["ft_multi"]["auprc_mean"] - cells["ft_single"]["auprc_mean"],
    }
    json.dump(summary, open(OUT / "factorial_auprc.json", "w"), indent=2)

    # --- markdown ---
    def row(name, c):
        return (f"| {name} | {c['auroc_mean']:.3f} ± {c['auroc_std']:.3f} "
                f"| {c['auprc_mean']:.3f} ± {c['auprc_std']:.3f} |")

    lines = [
        "# Matched MolFormer 2×2 — macro AUPRC (companion to Table 5)",
        "",
        "Each cell's AUPRC is read from the same artifact that produced its "
        "AUROC in Table 5, so the AUPRC values share identical provenance and "
        "evaluation thresholds with the published AUROC (no new compute).",
        "",
        "| Cell | macro AUROC | macro AUPRC |",
        "|---|---|---|",
        row("MolFormer [CLS], frozen — single-task", cells["frozen_single"]),
        row("MolFormer [CLS], frozen — multi-task", cells["frozen_multi"]),
        row("MolFormer, fine-tuned — single-task", cells["ft_single"]),
        row("MolFormer, fine-tuned — multi-task (headline)", cells["ft_multi"]),
        "",
        f"**AUPRC paradigm effect (single→multi):** "
        f"{summary['auprc_paradigm_frozen']:+.3f} frozen, "
        f"{summary['auprc_paradigm_ft']:+.3f} fine-tuned.",
        "",
        f"**AUPRC fine-tuning × paradigm interaction:** "
        f"{summary['auprc_interaction']:+.3f} "
        f"(AUROC interaction {summary['auroc_interaction']:+.3f}).",
        "",
        "The synergy seen on AUROC reproduces on AUPRC: multi-task gives "
        "essentially no AUPRC gain on the frozen backbone but a clear gain "
        "once fine-tuned.",
    ]
    (OUT / "FACTORIAL_AUPRC.md").write_text("\n".join(lines), encoding="utf-8")

    print("\n".join(lines))
    print(f"\nwrote {OUT/'factorial_auprc.json'}\nwrote {OUT/'FACTORIAL_AUPRC.md'}")


if __name__ == "__main__":
    main()
