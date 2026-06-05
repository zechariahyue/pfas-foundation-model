"""Aggregate Stage-2 5-fold results and write the headline summary."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"d:/PFas")
DIR = ROOT / "plan_b/outputs/molformer_pfas_da_ft"
OUT_MD = ROOT / "plan_b/outputs/stage2_5fold_summary.md"
OUT_PER_EP = ROOT / "plan_b/outputs/stage2_per_endpoint_5fold.csv"
BASE_DIFF = ROOT / "plan_b/outputs/baseline_morgan_rf_difficulty.csv"

# --- Load all 5 folds ---
fold_data = {}
for k in range(5):
    p = DIR / f"fold_{k}.json"
    if not p.exists():
        print(f"missing {p}")
        continue
    fold_data[k] = json.loads(p.read_text(encoding="utf-8"))

if not fold_data:
    raise SystemExit("no fold JSONs found")

ep_ids = fold_data[0]["endpoint_ids"]

# --- Per-fold macro AUROC / AUPRC ---
print(f"=== Stage-2 5-fold macro metrics (best-epoch per fold) ===\n")
macro_auroc, macro_auprc, best_epochs = [], [], []
for k, d in sorted(fold_data.items()):
    macro_auroc.append(d["metrics"]["macro_auroc"])
    macro_auprc.append(d["metrics"]["macro_auprc"])
    best_epochs.append(d["epoch"])
    print(f"  fold {k}: best_epoch={d['epoch']:>2}  "
          f"macro_auroc={d['metrics']['macro_auroc']:.4f}  "
          f"macro_auprc={d['metrics']['macro_auprc']:.4f}")
print(f"\n  MEAN: macro_auroc={np.mean(macro_auroc):.4f} ± {np.std(macro_auroc):.4f}")
print(f"        macro_auprc={np.mean(macro_auprc):.4f} ± {np.std(macro_auprc):.4f}")

# --- Per-endpoint AUROC matrix (folds x endpoints) ---
auroc_matrix = np.array([d["metrics"]["per_endpoint_auroc"] for d in fold_data.values()])
auprc_matrix = np.array([d["metrics"]["per_endpoint_auprc"] for d in fold_data.values()])
n_val_matrix = np.array([d["metrics"]["per_endpoint_n_val"] for d in fold_data.values()])

per_ep_df = pd.DataFrame({
    "endpoint_id": ep_ids,
    "stage2_auroc_mean": np.nanmean(auroc_matrix, axis=0),
    "stage2_auroc_std":  np.nanstd(auroc_matrix, axis=0),
    "stage2_auprc_mean": np.nanmean(auprc_matrix, axis=0),
    "stage2_auprc_std":  np.nanstd(auprc_matrix, axis=0),
    "stage2_avg_n_val":  n_val_matrix.mean(axis=0),
    "stage2_folds_with_metric": (~np.isnan(auroc_matrix)).sum(axis=0),
})
per_ep_df["aeid"] = per_ep_df["endpoint_id"].str.replace("aeid_", "").astype(int)

# --- Join with Morgan+RF baseline ---
base = pd.read_csv(BASE_DIFF)
base["aeid"] = base["endpoint_id"].str.replace("aeid_", "").astype(int)
merged = per_ep_df.merge(
    base[["aeid", "auroc_mean", "auroc_std", "difficulty",
          "n_active", "n_total", "assay_name",
          "assay_component_endpoint_name", "tissue"]]
        .rename(columns={"auroc_mean": "baseline_auroc_mean",
                         "auroc_std":  "baseline_auroc_std"}),
    on="aeid", how="left",
)
merged["delta_auroc"] = merged["stage2_auroc_mean"] - merged["baseline_auroc_mean"]
merged.to_csv(OUT_PER_EP, index=False)
print(f"\nwrote {OUT_PER_EP}")

# --- Bin breakdown ---
bin_summary = (
    merged.dropna(subset=["baseline_auroc_mean"])
          .groupby("difficulty", dropna=False)
          .agg(n=("aeid", "count"),
               base_auroc=("baseline_auroc_mean", "mean"),
               s2_auroc=("stage2_auroc_mean", "mean"),
               delta=("delta_auroc", "mean"),
               s2_wins=("delta_auroc", lambda s: int((s > 0).sum())))
          .round(3)
)

# --- Markdown summary ---
both = merged.dropna(subset=["stage2_auroc_mean", "baseline_auroc_mean"])
n_both = len(both)
s2_wins = int((both["delta_auroc"] > 0).sum())
mean_delta = float(both["delta_auroc"].mean())
median_delta = float(both["delta_auroc"].median())

with OUT_MD.open("w", encoding="utf-8") as f:
    f.write("# Stage-2 multi-task fine-tune — 5-fold headline\n\n")
    f.write("Model: PFAS-MolFormer (Stage-1 domain-adapted on PFASSTRUCT) + "
            "multi-task heads on **156 ToxCast endpoints**.\n")
    f.write("Splits: ButinaKFold (Tanimoto 0.6 cutoff) — 5 folds.\n\n")

    f.write("## Macro metrics (best-epoch per fold)\n\n")
    f.write("| Fold | Best epoch | Macro AUROC | Macro AUPRC |\n")
    f.write("|---:|---:|---:|---:|\n")
    for k in sorted(fold_data):
        d = fold_data[k]
        f.write(f"| {k} | {d['epoch']} | "
                f"{d['metrics']['macro_auroc']:.4f} | "
                f"{d['metrics']['macro_auprc']:.4f} |\n")
    f.write(f"| **mean ± std** | — | **{np.mean(macro_auroc):.4f} ± "
            f"{np.std(macro_auroc):.4f}** | **{np.mean(macro_auprc):.4f} ± "
            f"{np.std(macro_auprc):.4f}** |\n\n")

    f.write("## Apples-to-apples vs Morgan+RF (single-task) baseline\n\n")
    f.write(f"- Endpoints with both metrics non-NaN: **{n_both}**\n")
    f.write(f"- Stage-2 wins: **{s2_wins} / {n_both}** "
            f"({100*s2_wins/n_both:.1f}%)\n")
    f.write(f"- Mean Δ AUROC (Stage-2 − baseline): **{mean_delta:+.4f}**\n")
    f.write(f"- Median Δ AUROC: **{median_delta:+.4f}**\n\n")

    f.write("## By baseline-difficulty bin\n\n")
    f.write(bin_summary.to_markdown())
    f.write("\n\n")

    # Top 15 biggest gains
    top_gains = both.sort_values("delta_auroc", ascending=False).head(15)
    f.write("## Top 15 endpoints with biggest Stage-2 gains\n\n")
    f.write(top_gains[["endpoint_id", "n_active", "baseline_auroc_mean",
                       "stage2_auroc_mean", "delta_auroc",
                       "assay_name", "assay_component_endpoint_name"]]
                .to_markdown(index=False, floatfmt=".3f"))
    f.write("\n\n## Bottom 15 (Stage-2 lost or tied)\n\n")
    bottom = both.sort_values("delta_auroc").head(15)
    f.write(bottom[["endpoint_id", "n_active", "baseline_auroc_mean",
                    "stage2_auroc_mean", "delta_auroc",
                    "assay_name", "assay_component_endpoint_name"]]
                .to_markdown(index=False, floatfmt=".3f"))
    f.write("\n")

print(f"wrote {OUT_MD}\n")
print(bin_summary.to_string())
