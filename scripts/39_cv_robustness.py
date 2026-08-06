"""Task 39 — is 5-fold cluster-out CV robust on a 209-compound set?

Question addressed: with only 209 compounds, is a single 5-fold
cluster-out partition enough, or does the result depend on which partition
was drawn?

Two protocols, both on the headline model (off-the-shelf MolFormer-XL + 156
multi-task heads, identical recipe to Table 1):

  --mode repeated
      The 5-fold Tanimoto-Butina partition is regenerated under several
      different seeds and the whole 5-fold CV is repeated. This separates
      "the result depends on this particular partition" from "the result is a
      property of the data". 5 folds x N seeds fine-tunes.

  --mode loco
      Leave-one-cluster-out: each of the raw Butina clusters is held out in
      turn and the model is retrained on the rest. Because most clusters are
      small, per-cluster AUROC is not meaningful, so out-of-fold predictions
      are *pooled* across all held-out clusters and endpoint-level AUROC is
      computed once on the pooled predictions. This is the leave-one-out limit
      of the cluster-out protocol. One fine-tune per cluster.

Outputs
-------
plan_b/outputs/cv_robustness_repeated.json
plan_b/outputs/cv_robustness_loco.json
plan_b/outputs/CV_ROBUSTNESS.md
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.DataStructs import BulkTanimotoSimilarity
from rdkit.ML.Cluster import Butina
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402

RDLogger.DisableLog("rdApp.*")

OUTPUTS = PROJECT / "plan_b/outputs"
CONFIG = PROJECT / "plan_b/configs/finetune_v0_no_da.yaml"
SCRATCH = OUTPUTS / "cv_robustness_runs"
SCRATCH.mkdir(parents=True, exist_ok=True)

# Import train_fold from the numeric-prefixed Stage-2 script.
_spec = importlib.util.spec_from_file_location(
    "stage2", PROJECT / "plan_b/scripts/09_stage2_multitask_finetune.py")
_stage2 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_stage2)
train_fold = _stage2.train_fold


def butina_clusters(smiles: list[str], cutoff: float = 0.6) -> list[list[int]]:
    fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)
           for s in smiles]
    dists: list[float] = []
    for i in range(1, len(fps)):
        dists.extend(1.0 - s for s in BulkTanimotoSimilarity(fps[i], fps[:i]))
    return [list(c) for c in
            Butina.ClusterData(dists, len(fps), 1.0 - cutoff, isDistData=True)]


def macro_from_predictions(L, Y, M, K) -> tuple[float, float, list, list]:
    au, ap = [], []
    for k in range(K):
        m = M[:, k] > 0
        if m.sum() < 5 or len(np.unique(Y[m, k])) < 2:
            au.append(np.nan); ap.append(np.nan); continue
        au.append(roc_auc_score(Y[m, k], L[m, k]))
        ap.append(average_precision_score(Y[m, k], L[m, k]))
    return (float(np.nanmean(au)), float(np.nanmean(ap)), au, ap)


def run_repeated(seeds: list[int]) -> dict:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    df, endpoint_ids = load_multitask_labels(
        Path(cfg["data"]["labels_dir"]), Path(cfg["data"]["pfasstruct_csv"]),
        endpoint_filter=cfg["data"].get("endpoint_filter", "aeid_"))
    smiles = df["smiles"].astype(str).tolist()
    K = len(endpoint_ids)
    out = {"protocol": "repeated 5-fold Tanimoto-Butina CV over split seeds",
           "seeds": seeds, "per_seed": []}

    for seed in seeds:
        cache = SCRATCH / f"repeated_seed{seed}.json"
        if cache.exists():
            rec = json.loads(cache.read_text(encoding="utf-8"))
            out["per_seed"].append(rec)
            print(f"[seed {seed}] cached: macro AUROC {rec['macro_auroc_mean']:.4f}",
                  flush=True)
            continue
        c = json.loads(json.dumps(cfg))
        c["data"]["scaffold_split"]["seed"] = seed
        c["training"]["seed"] = seed
        c["training"]["output_dir"] = str(SCRATCH / f"seed{seed}")
        Path(c["training"]["output_dir"]).mkdir(parents=True, exist_ok=True)
        splits = list(ScaffoldKFold(n_folds=5, seed=seed).split(smiles))
        fa, fp_ = [], []
        t0 = time.time()
        for f, (tr, va) in enumerate(splits):
            r = train_fold(c, f, tr, va, df, endpoint_ids)
            m = r.get("metrics") or {}
            fa.append(m.get("macro_auroc", np.nan))
            fp_.append(m.get("macro_auprc", np.nan))
            print(f"[seed {seed}] fold {f}: AUROC {fa[-1]:.4f}", flush=True)
        rec = {"seed": seed, "fold_sizes": [int(len(v)) for _, v in splits],
               "per_fold_auroc": fa, "per_fold_auprc": fp_,
               "macro_auroc_mean": float(np.nanmean(fa)),
               "macro_auroc_std": float(np.nanstd(fa)),
               "macro_auprc_mean": float(np.nanmean(fp_)),
               "minutes": round((time.time() - t0) / 60, 1)}
        cache.write_text(json.dumps(rec, indent=2), encoding="utf-8")
        out["per_seed"].append(rec)
        print(f"[seed {seed}] macro AUROC {rec['macro_auroc_mean']:.4f} "
              f"+/- {rec['macro_auroc_std']:.4f}  ({rec['minutes']} min)", flush=True)

    means = [r["macro_auroc_mean"] for r in out["per_seed"]]
    out["across_seed_mean"] = float(np.mean(means))
    out["across_seed_std"] = float(np.std(means))
    out["across_seed_range"] = [float(np.min(means)), float(np.max(means))]
    (OUTPUTS / "cv_robustness_repeated.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    return out


def run_loco() -> dict:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    df, endpoint_ids = load_multitask_labels(
        Path(cfg["data"]["labels_dir"]), Path(cfg["data"]["pfasstruct_csv"]),
        endpoint_filter=cfg["data"].get("endpoint_filter", "aeid_"))
    smiles = df["smiles"].astype(str).tolist()
    n, K = len(smiles), len(endpoint_ids)
    clusters = butina_clusters(smiles)
    print(f"leave-one-cluster-out: {len(clusters)} clusters over {n} PFAS "
          f"(sizes {sorted((len(c) for c in clusters), reverse=True)[:8]} ...)",
          flush=True)

    c = json.loads(json.dumps(cfg))
    c["training"]["output_dir"] = str(SCRATCH / "loco")
    Path(c["training"]["output_dir"]).mkdir(parents=True, exist_ok=True)

    L = np.full((n, K), np.nan)
    all_idx = np.arange(n)
    t0 = time.time()
    for ci, members in enumerate(clusters):
        cache = SCRATCH / f"loco_cluster{ci}.npz"
        if cache.exists():
            d = np.load(cache)
            L[d["idx"]] = d["logits"]
            continue
        va = np.array(sorted(members), dtype=np.int64)
        tr = np.setdiff1d(all_idx, va, assume_unique=True)
        r = train_fold(c, ci, tr, va, df, endpoint_ids)
        pred = SCRATCH / f"loco/fold_{ci}_predictions.npz"
        if not pred.exists():
            print(f"  cluster {ci}: no predictions written, skipping", flush=True)
            continue
        d = np.load(pred)
        np.savez_compressed(cache, idx=d["val_idx"], logits=d["logits"])
        L[d["val_idx"]] = d["logits"]
        done = ci + 1
        print(f"  cluster {ci+1}/{len(clusters)} (n={len(va)})  "
              f"elapsed {(time.time()-t0)/60:.1f} min  "
              f"eta {(time.time()-t0)/60/done*(len(clusters)-done):.0f} min",
              flush=True)

    Yraw = df[endpoint_ids].to_numpy(dtype=float)
    M = (Yraw >= 0) & np.isfinite(L)
    Y = np.where(Yraw >= 0, Yraw, 0.0)
    au, ap, per_au, per_ap = macro_from_predictions(L, Y, M.astype(float), K)
    out = {
        "protocol": "leave-one-Butina-cluster-out, predictions pooled across all "
                    "held-out clusters before computing per-endpoint AUROC",
        "n_clusters": len(clusters),
        "cluster_size_distribution": {
            "max": int(max(len(x) for x in clusters)),
            "median": float(np.median([len(x) for x in clusters])),
            "n_singletons": int(sum(1 for x in clusters if len(x) == 1)),
        },
        "n_compounds_with_pooled_prediction": int(np.isfinite(L).any(axis=1).sum()),
        "pooled_macro_auroc": au, "pooled_macro_auprc": ap,
        "per_endpoint_auroc": per_au,
        "minutes": round((time.time() - t0) / 60, 1),
    }
    (OUTPUTS / "cv_robustness_loco.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    print(f"pooled leave-one-cluster-out macro AUROC: {au:.4f}", flush=True)
    return out


def write_md() -> None:
    md = ["# Cross-validation robustness on 209 compounds", "",
          "Added during peer review.", ""]
    rp = OUTPUTS / "cv_robustness_repeated.json"
    lp = OUTPUTS / "cv_robustness_loco.json"
    if rp.exists():
        d = json.loads(rp.read_text(encoding="utf-8"))
        md += ["## Repeated 5-fold cluster-out CV over independent partitions", "",
               "| Split seed | fold sizes | macro AUROC (mean ± SD over 5 folds) |",
               "|---|---|---:|"]
        for r in d["per_seed"]:
            md.append(f"| {r['seed']} | {', '.join(str(s) for s in r['fold_sizes'])} "
                      f"| {r['macro_auroc_mean']:.3f} ± {r['macro_auroc_std']:.3f} |")
        md += ["",
               f"Across partitions: **{d['across_seed_mean']:.3f} ± "
               f"{d['across_seed_std']:.3f}** "
               f"(range {d['across_seed_range'][0]:.3f}-{d['across_seed_range'][1]:.3f}).",
               ""]
    if lp.exists():
        d = json.loads(lp.read_text(encoding="utf-8"))
        md += ["## Leave-one-cluster-out (the leave-one-out limit)", "",
               f"- {d['n_clusters']} Butina clusters "
               f"({d['cluster_size_distribution']['n_singletons']} singletons, "
               f"largest {d['cluster_size_distribution']['max']})",
               f"- one model retrained per held-out cluster; predictions pooled "
               f"over {d['n_compounds_with_pooled_prediction']} compounds",
               f"- pooled macro AUROC **{d['pooled_macro_auroc']:.3f}**, "
               f"macro AUPRC {d['pooled_macro_auprc']:.3f}",
               f"- wall clock {d['minutes']} min", ""]
    md += ["Reference: the reported 5-fold result is 0.764 ± 0.100.", "",
           "Generated by `plan_b/scripts/39_cv_robustness.py`."]
    (OUTPUTS / "CV_ROBUSTNESS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["repeated", "loco", "md"], required=True)
    ap.add_argument("--seeds", type=int, nargs="*", default=[42, 7, 123, 2024, 31337])
    a = ap.parse_args()
    if a.mode == "repeated":
        run_repeated(a.seeds)
    elif a.mode == "loco":
        run_loco()
    write_md()
