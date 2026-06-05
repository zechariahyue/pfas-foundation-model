"""Task 32 — multi-task GNN baseline for PFAS bioactivity.

Adds a graph-neural-network comparator (pure-torch MPNN, pfas_b.graph_gnn)
under the SAME 5-fold ButinaKFold protocol, same 156-endpoint multi-task head,
and same masked BCE loss as the headline MolFormer model. This widens the
comparator set beyond fingerprints (Morgan RF/XGB) and the transformer
foundation models (MolFormer, ChemBERTa): a graph model trained from scratch
on the 209 PFAS.

Run:  python d:/PFas/plan_b/scripts/32_gnn_baseline.py
Output: outputs/baseline_gnn/{fold_*.json, summary.json}, outputs/GNN_BASELINE.md
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import get_cosine_schedule_with_warmup

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels, masked_bce_loss  # noqa: E402
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402
from pfas_b.graph_gnn import (MultiTaskGNN, smiles_to_graph, collate)  # noqa: E402

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUT_DIR = PROJECT / "plan_b/outputs/baseline_gnn"
OUT_MD = PROJECT / "plan_b/outputs/GNN_BASELINE.md"

SEED = 42
N_FOLDS = 5
EPOCHS = 200
BATCH = 32
LR = 1.0e-3
WEIGHT_DECAY = 1.0e-4
WARMUP_RATIO = 0.1
DIM = 128
N_LAYERS = 4
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def macro(Y, scores, mask):
    au, ap = [], []
    for k in range(Y.shape[1]):
        mk = mask[:, k] > 0
        if mk.sum() < 5 or len(np.unique(Y[mk, k])) < 2:
            continue
        au.append(roc_auc_score(Y[mk, k], scores[mk, k]))
        ap.append(average_precision_score(Y[mk, k], scores[mk, k]))
    return (float(np.mean(au)) if au else np.nan,
            float(np.mean(ap)) if ap else np.nan,
            len(au))


def batch_forward(model, graphs, idx, device):
    """Forward a list of graph indices (one collated batch)."""
    g = [graphs[i] for i in idx]
    x, ei, ea, batch = collate(g)
    x = x.to(device); ei = ei.to(device); ea = ea.to(device); batch = batch.to(device)
    return model(x, ei, ea, batch, len(idx))


def train_fold(graphs, Yb, mask, tr, va, K, seed):
    torch.manual_seed(seed)
    model = MultiTaskGNN(K, dim=DIM, n_layers=N_LAYERS).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n = len(tr)
    spe = max(1, (n + BATCH - 1) // BATCH)
    tot = spe * EPOCHS
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP_RATIO * tot), tot)
    yt = torch.tensor(Yb, dtype=torch.float32, device=DEVICE)
    mt = torch.tensor(mask, dtype=torch.float32, device=DEVICE)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(EPOCHS):
        perm = tr[torch.randperm(n, generator=g).numpy()]
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            logit = batch_forward(model, graphs, b, DEVICE)
            loss = masked_bce_loss(logit, yt[b], mt[b])
            loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        scores = batch_forward(model, graphs, va, DEVICE).float().cpu().numpy()
    return scores


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT)
    smiles = df["smiles"].astype(str).tolist()
    Y = df[endpoint_ids].to_numpy().astype(np.float32)
    mask = (Y >= 0).astype(np.float32)
    Yb = np.where(mask > 0, Y, 0.0).astype(np.float32)
    K = len(endpoint_ids)
    print(f"{len(smiles)} PFAS x {K} endpoints  device={DEVICE}", flush=True)

    graphs = [smiles_to_graph(s) for s in smiles]
    bad = [i for i, g in enumerate(graphs) if g is None]
    if bad:
        print(f"WARNING: {len(bad)} unparseable SMILES (using zero graph)", flush=True)
        for i in bad:
            graphs[i] = (np.zeros((1, graphs[0][0].shape[1]), np.float32),
                         np.array([[0], [0]], np.int64),
                         np.zeros((1, graphs[0][2].shape[1]), np.float32))

    splits = list(ScaffoldKFold(n_folds=N_FOLDS, seed=SEED).split(smiles))
    au_f, ap_f, nev_f = [], [], []
    for fi, (tr, va) in enumerate(splits):
        t0 = time.time()
        sc = train_fold(graphs, Yb, mask, tr, va, K, SEED)
        a, ap_, nev = macro(Yb[va], sc, mask[va])
        au_f.append(a); ap_f.append(ap_); nev_f.append(nev)
        json.dump({"fold": fi, "macro_auroc": a, "macro_auprc": ap_,
                   "n_endpoints_evaluable": nev},
                  open(OUT_DIR / f"fold_{fi}.json", "w"), indent=2)
        print(f"  fold {fi}: AUROC {a:.4f}  AUPRC {ap_:.4f}  "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)

    summary = {
        "model": "multi-task MPNN (pure-torch GINE, from scratch)",
        "macro_auroc_mean": float(np.nanmean(au_f)),
        "macro_auroc_std": float(np.nanstd(au_f)),
        "macro_auprc_mean": float(np.nanmean(ap_f)),
        "macro_auprc_std": float(np.nanstd(ap_f)),
        "per_fold_auroc": au_f, "per_fold_auprc": ap_f,
        "epochs": EPOCHS, "dim": DIM, "n_layers": N_LAYERS,
    }
    json.dump(summary, open(OUT_DIR / "summary.json", "w"), indent=2)

    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# Multi-task GNN baseline (pure-torch MPNN)\n\n")
        f.write(f"GINE-style message-passing network on RDKit atom/bond "
                f"features, trained from scratch under the same 5-fold "
                f"ButinaKFold protocol and the same 156-endpoint multi-task "
                f"masked-BCE head as the headline MolFormer model.\n\n")
        f.write(f"- **macro AUROC: {summary['macro_auroc_mean']:.3f} ± "
                f"{summary['macro_auroc_std']:.3f}**\n")
        f.write(f"- macro AUPRC: {summary['macro_auprc_mean']:.3f} ± "
                f"{summary['macro_auprc_std']:.3f}\n")
        f.write(f"- per-fold AUROC: "
                + ", ".join(f"{x:.3f}" for x in au_f) + "\n\n")
        f.write("## Comparator context (macro AUROC, same CV)\n\n")
        f.write("| Model | macro AUROC |\n|---|---|\n")
        f.write("| Morgan + Random Forest | 0.40 |\n")
        f.write("| Morgan + XGBoost | 0.58 |\n")
        f.write(f"| **Multi-task GNN (this work)** | "
                f"**{summary['macro_auroc_mean']:.3f}** |\n")
        f.write("| MolFormer [CLS] frozen + multi-task | 0.638 |\n")
        f.write("| Off-the-shelf MolFormer + multi-task (headline) | 0.764 |\n")
    print(f"\n=== GNN macro AUROC {summary['macro_auroc_mean']:.4f} "
          f"+/- {summary['macro_auroc_std']:.4f} ===")
    print(f"wrote {OUT_MD}")


if __name__ == "__main__":
    main()
