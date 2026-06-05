"""Task 22 — 2x2 factorial ablation: representation x learning paradigm.

Closes the standing review concern that the headline comparison
(MolFormer + multi-task  vs  Morgan-FP + single-task) varies two factors at
once. This script holds everything else constant and varies exactly two
factors on identical 5-fold Tanimoto-Butina splits:

    representation : {Morgan-FP 2048-bit, MolFormer-XL [CLS] 768-d (frozen)}
    paradigm       : {single-task (one MLP per endpoint),
                      multi-task (shared trunk + 156 heads, masked BCE)}

All four cells use the SAME MLP head architecture, optimiser, epoch budget,
feature standardisation, folds and seed. Features are frozen (precomputed)
in every cell, so the only axes that move are representation and paradigm.
Note: the headline paper model additionally fine-tunes the MolFormer
backbone -- that "frozen vs fine-tuned" axis is deliberately held constant
here so the 2x2 is clean.

Run:
    python d:/PFas/plan_b/scripts/22_factorial_ablation.py

Output:
    plan_b/outputs/factorial_ablation/results.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))

from pfas_b.baselines import morgan_fp  # noqa: E402
from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUT_DIR = PROJECT / "plan_b/outputs/factorial_ablation"
BACKBONE = "ibm/MoLFormer-XL-both-10pct"

SEED = 42
N_FOLDS = 5
EPOCHS = 200
LR = 1.0e-3
WEIGHT_DECAY = 0.01
HEAD_HIDDEN = 512
HEAD_DROPOUT = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# --------------------------------------------------------------------------
# Model — same trunk for both paradigms; K=1 is single-task, K=156 multi-task
# --------------------------------------------------------------------------
class MLPHead(nn.Module):
    def __init__(self, in_dim: int, n_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(in_dim, HEAD_HIDDEN),
            nn.GELU(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HEAD_HIDDEN, n_out),
        )

    def forward(self, x):
        return self.net(x)


def masked_bce(logits, labels, mask):
    raw = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (raw * mask).sum() / mask.sum().clamp_min(1.0)


def standardize(train_x: np.ndarray, *others: np.ndarray):
    mu = train_x.mean(axis=0, keepdims=True)
    sd = train_x.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return tuple((a - mu) / sd for a in (train_x, *others))


def fold_macro(y_true_cols, y_score_cols, mask_cols):
    """Per-endpoint AUROC/AUPRC for one fold, then nan-mean over endpoints."""
    aurocs, auprcs = [], []
    K = y_true_cols.shape[1]
    for k in range(K):
        mk = mask_cols[:, k] > 0
        if mk.sum() < 5:
            aurocs.append(np.nan); auprcs.append(np.nan); continue
        yt, ys = y_true_cols[mk, k], y_score_cols[mk, k]
        if len(np.unique(yt)) < 2:
            aurocs.append(np.nan); auprcs.append(np.nan); continue
        aurocs.append(roc_auc_score(yt, ys))
        auprcs.append(average_precision_score(yt, ys))
    return (np.array(aurocs, dtype=float), np.array(auprcs, dtype=float))


# --------------------------------------------------------------------------
# Training routines
# --------------------------------------------------------------------------
def train_multitask(Xtr, Ytr, Mtr, Xva, in_dim, K):
    torch.manual_seed(SEED)
    model = MLPHead(in_dim, K).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    xtr = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    ytr = torch.tensor(Ytr, dtype=torch.float32, device=DEVICE)
    mtr = torch.tensor(Mtr, dtype=torch.float32, device=DEVICE)
    model.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = masked_bce(model(xtr), ytr, mtr)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(Xva, dtype=torch.float32, device=DEVICE))
    return logits.float().cpu().numpy()


def train_singletask(Xtr, ytr, Xva, in_dim):
    torch.manual_seed(SEED)
    model = MLPHead(in_dim, 1).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    xtr = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ytr.reshape(-1, 1), dtype=torch.float32, device=DEVICE)
    model.train()
    for _ in range(EPOCHS):
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(model(xtr), yt)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(Xva, dtype=torch.float32, device=DEVICE))
    return logits.float().cpu().numpy().ravel()


def run_cell(name, feats, splits, Y, mask, endpoint_ids, paradigm):
    """Return dict with per-fold macro AUROC/AUPRC for one 2x2 cell."""
    K = Y.shape[1]
    in_dim = feats.shape[1]
    per_fold_auroc, per_fold_auprc = [], []
    t0 = time.time()
    for f, (tr, va) in enumerate(splits):
        Xtr_raw, Xva_raw = feats[tr], feats[va]
        Xtr, Xva = standardize(Xtr_raw, Xva_raw)
        if paradigm == "multitask":
            Ytr = np.where(mask[tr] > 0, Y[tr], 0.0).astype(np.float32)
            scores = train_multitask(Xtr, Ytr, mask[tr].astype(np.float32),
                                     Xva, in_dim, K)
        else:  # single-task: one MLP per endpoint
            scores = np.full((len(va), K), np.nan, dtype=np.float32)
            for k in range(K):
                trk = tr[mask[tr, k] > 0]
                vak_local = mask[va, k] > 0
                if len(trk) < 5 or len(np.unique(Y[trk, k])) < 2:
                    continue
                Xtrk, Xvak = standardize(feats[trk], Xva)
                pred = train_singletask(Xtrk, Y[trk, k], Xvak, in_dim)
                scores[vak_local, k] = pred[vak_local]
        au, ap = fold_macro(Y[va], scores, mask[va])
        per_fold_auroc.append(au)
        per_fold_auprc.append(ap)
        print(f"  [{name}] fold {f}: macro AUROC {np.nanmean(au):.4f}  "
              f"AUPRC {np.nanmean(ap):.4f}", flush=True)
    fold_auroc = np.array([np.nanmean(a) for a in per_fold_auroc])
    fold_auprc = np.array([np.nanmean(a) for a in per_fold_auprc])
    print(f"  [{name}] DONE  macro AUROC {fold_auroc.mean():.4f} "
          f"+/- {fold_auroc.std():.4f}  ({time.time()-t0:.0f}s)", flush=True)
    return {
        "cell": name,
        "macro_auroc_mean": float(fold_auroc.mean()),
        "macro_auroc_std": float(fold_auroc.std()),
        "macro_auprc_mean": float(fold_auprc.mean()),
        "macro_auprc_std": float(fold_auprc.std()),
        "per_fold_auroc": fold_auroc.tolist(),
        "per_fold_auprc": fold_auprc.tolist(),
        "per_endpoint_auroc_by_fold": [a.tolist() for a in per_fold_auroc],
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"device: {DEVICE}", flush=True)

    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT)
    smiles = df["smiles"].astype(str).tolist()
    K = len(endpoint_ids)
    print(f"label matrix: {len(df)} PFAS x {K} endpoints", flush=True)

    Yraw = df[endpoint_ids].to_numpy().astype(np.float32)   # -1 = unlabelled
    mask = (Yraw >= 0.0).astype(np.float32)
    Y = np.where(mask > 0, Yraw, 0.0).astype(np.float32)

    splits = list(ScaffoldKFold(n_folds=N_FOLDS, seed=SEED).split(smiles))

    # --- representation 1: Morgan fingerprints --------------------------
    print("featurising: Morgan-FP 2048-bit ...", flush=True)
    fp = np.stack([morgan_fp(s).astype(np.float32) for s in smiles])

    # --- representation 2: MolFormer [CLS], frozen ----------------------
    print("featurising: MolFormer-XL [CLS] (frozen) ...", flush=True)
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(BACKBONE, trust_remote_code=True)
    bb = AutoModel.from_pretrained(BACKBONE, trust_remote_code=True).to(DEVICE).eval()
    cls = []
    with torch.no_grad():
        for i in range(0, len(smiles), 64):
            enc = tok(smiles[i:i + 64], truncation=True, padding="max_length",
                      max_length=202, return_tensors="pt").to(DEVICE)
            out = bb(input_ids=enc["input_ids"],
                     attention_mask=enc["attention_mask"])
            last = out.last_hidden_state if hasattr(out, "last_hidden_state") \
                else out[0]
            cls.append(last[:, 0, :].float().cpu().numpy())
    cls = np.concatenate(cls, axis=0)
    del bb
    if DEVICE == "cuda":
        torch.cuda.empty_cache()
    print(f"  Morgan-FP {fp.shape}   MolFormer-CLS {cls.shape}", flush=True)

    reps = {"MorganFP": fp, "MolFormerCLS": cls}
    grid = {}
    for rep_name, feats in reps.items():
        for paradigm in ("singletask", "multitask"):
            name = f"{rep_name}+{paradigm}"
            print(f"\n=== {name} ===", flush=True)
            grid[name] = run_cell(name, feats, splits, Y, mask,
                                  endpoint_ids, paradigm)

    # --- factorial effect estimates -------------------------------------
    def auroc(n):
        return grid[n]["macro_auroc_mean"]
    summary = {
        "main_effect_representation_singletask":
            auroc("MolFormerCLS+singletask") - auroc("MorganFP+singletask"),
        "main_effect_representation_multitask":
            auroc("MolFormerCLS+multitask") - auroc("MorganFP+multitask"),
        "main_effect_paradigm_morganfp":
            auroc("MorganFP+multitask") - auroc("MorganFP+singletask"),
        "main_effect_paradigm_molformer":
            auroc("MolFormerCLS+multitask") - auroc("MolFormerCLS+singletask"),
    }
    summary["mean_effect_representation"] = 0.5 * (
        summary["main_effect_representation_singletask"]
        + summary["main_effect_representation_multitask"])
    summary["mean_effect_paradigm"] = 0.5 * (
        summary["main_effect_paradigm_morganfp"]
        + summary["main_effect_paradigm_molformer"])
    summary["interaction"] = (
        summary["main_effect_paradigm_molformer"]
        - summary["main_effect_paradigm_morganfp"])

    result = {
        "design": "2x2 factorial: representation x paradigm, frozen features",
        "n_pfas": len(df), "n_endpoints": K, "n_folds": N_FOLDS,
        "epochs": EPOCHS, "lr": LR, "seed": SEED,
        "grid": grid, "factorial_summary": summary,
    }
    out = OUT_DIR / "results.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\n=== 2x2 FACTORIAL ABLATION (macro AUROC) ===", flush=True)
    print(f"{'':18s} {'single-task':>14s} {'multi-task':>14s}", flush=True)
    for rep in reps:
        s = grid[f"{rep}+singletask"]["macro_auroc_mean"]
        m = grid[f"{rep}+multitask"]["macro_auroc_mean"]
        print(f"{rep:18s} {s:14.3f} {m:14.3f}", flush=True)
    print(f"\nmean effect of representation (MolFormer - Morgan): "
          f"{summary['mean_effect_representation']:+.3f}", flush=True)
    print(f"mean effect of paradigm (multi - single):           "
          f"{summary['mean_effect_paradigm']:+.3f}", flush=True)
    print(f"interaction:                                        "
          f"{summary['interaction']:+.3f}", flush=True)
    print(f"\nwrote {out}", flush=True)


if __name__ == "__main__":
    main()
