"""Task 23 — single-task fine-tuned MolFormer.

Completes a clean 2x2 over {frozen, fine-tuned} x {single-task, multi-task}
for the MolFormer representation, so the fine-tuning axis can be MEASURED
rather than inferred as a residual (closes paper discussion limitation v).

Existing cells:
  MolFormer frozen   + single-task  = 0.621  (Task 22 factorial)
  MolFormer frozen   + multi-task   = 0.651  (Task 22 factorial)
  MolFormer finetuned+ multi-task   = 0.764  (headline, molformer_no_da_ft)
Missing cell, computed here:
  MolFormer finetuned+ single-task  = ?

We fine-tune the full MolFormer-XL backbone separately for every endpoint,
using the SAME 2-stage recipe as the headline multi-task model (5 epochs
frozen-backbone head-warmup + 45 epochs full fine-tune, LR 3e-5, batch 16,
bf16) so the only thing that changes vs the headline model is single-task
vs multi-task. 156 endpoints x 5 folds = 780 backbone fine-tunes.

Resumable: writes one JSON per fold; rerun with --fold to redo a fold.

Run:
    python d:/PFas/plan_b/scripts/23_singletask_molformer_finetune.py --all-folds
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))

from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUT_DIR = PROJECT / "plan_b/outputs/singletask_molformer_ft"
BACKBONE = "ibm/MoLFormer-XL-both-10pct"

SEED = 42
N_FOLDS = 5
MAX_LEN = 202
N_EPOCHS = 50
FREEZE_FIRST = 5
LR = 3.0e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
BATCH = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class SingleTaskHead(nn.Module):
    """Backbone + one binary head on the [CLS] token (matches the
    multi-task architecture with n_endpoints = 1)."""

    def __init__(self, backbone, head_hidden: int = 512, dropout: float = 0.1):
        super().__init__()
        self.backbone = backbone
        h = backbone.config.hidden_size
        self.head = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(h, head_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(head_hidden, 1),
        )

    def set_backbone_grad(self, on: bool):
        for p in self.backbone.parameters():
            p.requires_grad = on

    def forward(self, ids, am):
        out = self.backbone(input_ids=ids, attention_mask=am)
        last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return self.head(last[:, 0, :]).squeeze(-1)


def train_one(backbone, pristine, tok_cache, tr_smiles_idx, y_tr,
              va_smiles_idx, all_ids, all_am):
    """Fine-tune a fresh single-task model for one (endpoint, fold)."""
    backbone.load_state_dict(pristine)            # reset to pretrained weights
    model = SingleTaskHead(backbone).to(DEVICE)

    ids_tr = all_ids[tr_smiles_idx]; am_tr = all_am[tr_smiles_idx]
    ids_va = all_ids[va_smiles_idx]; am_va = all_am[va_smiles_idx]
    yt = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    n = len(tr_smiles_idx)
    steps_per_epoch = max(1, (n + BATCH - 1) // BATCH)
    total_steps = steps_per_epoch * N_EPOCHS
    warmup = int(WARMUP_RATIO * total_steps)

    model.set_backbone_grad(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR, weight_decay=WEIGHT_DECAY)
    sched = get_cosine_schedule_with_warmup(opt, warmup, total_steps)
    step = 0
    g = torch.Generator(device="cpu").manual_seed(SEED)
    for epoch in range(N_EPOCHS):
        if epoch == FREEZE_FIRST:
            model.set_backbone_grad(True)
            opt = torch.optim.AdamW(model.parameters(), lr=LR,
                                    weight_decay=WEIGHT_DECAY)
            sched = get_cosine_schedule_with_warmup(opt, warmup,
                                                    total_steps - step)
        model.train()
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logit = model(ids_tr[b], am_tr[b])
                loss = F.binary_cross_entropy_with_logits(logit, yt[b])
            loss.backward()
            opt.step(); sched.step(); step += 1

    model.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        scores = []
        for i in range(0, len(va_smiles_idx), 64):
            logit = model(ids_va[i:i + 64], am_va[i:i + 64])
            scores.append(logit.float().cpu().numpy())
    return np.concatenate(scores)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--all-folds", action="store_true")
    p.add_argument("--fold", type=int, default=0)
    args = p.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"device: {DEVICE}", flush=True)

    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT)
    smiles = df["smiles"].astype(str).tolist()
    Y = df[endpoint_ids].to_numpy().astype(np.float32)   # -1 = unlabelled
    K = len(endpoint_ids)
    print(f"label matrix: {len(df)} PFAS x {K} endpoints", flush=True)

    splits = list(ScaffoldKFold(n_folds=N_FOLDS, seed=SEED).split(smiles))

    tok = AutoTokenizer.from_pretrained(BACKBONE, trust_remote_code=True)
    enc = tok(smiles, truncation=True, padding="max_length",
              max_length=MAX_LEN, return_tensors="pt")
    all_ids = enc["input_ids"].to(DEVICE)
    all_am = enc["attention_mask"].to(DEVICE)

    backbone = AutoModel.from_pretrained(BACKBONE, trust_remote_code=True).to(DEVICE)
    pristine = {k: v.detach().clone() for k, v in backbone.state_dict().items()}

    folds = list(range(N_FOLDS)) if args.all_folds else [args.fold]
    for f in folds:
        out_path = OUT_DIR / f"fold_{f}.json"
        if out_path.exists():
            print(f"fold {f} already done, skipping", flush=True)
            continue
        tr, va = splits[f]
        t0 = time.time()
        aurocs = np.full(K, np.nan); auprcs = np.full(K, np.nan)
        n_eval = 0
        for k in range(K):
            tr_k = tr[Y[tr, k] >= 0]
            va_k = va[Y[va, k] >= 0]
            y_tr = Y[tr_k, k]
            if len(tr_k) < 10 or len(np.unique(y_tr)) < 2 or len(va_k) < 5:
                continue
            y_va = Y[va_k, k]
            if len(np.unique(y_va)) < 2:
                continue
            scores = train_one(backbone, pristine, None, tr_k, y_tr,
                               va_k, all_ids, all_am)
            aurocs[k] = roc_auc_score(y_va, scores)
            auprcs[k] = average_precision_score(y_va, scores)
            n_eval += 1
            if n_eval % 25 == 0:
                print(f"  fold {f}: {n_eval} endpoints done "
                      f"({time.time()-t0:.0f}s)", flush=True)
        result = {
            "fold": f,
            "n_endpoints_evaluated": n_eval,
            "macro_auroc": float(np.nanmean(aurocs)),
            "macro_auprc": float(np.nanmean(auprcs)),
            "per_endpoint_auroc": aurocs.tolist(),
            "per_endpoint_auprc": auprcs.tolist(),
            "endpoint_ids": endpoint_ids,
        }
        out_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"fold {f}: macro AUROC {result['macro_auroc']:.4f}  "
              f"AUPRC {result['macro_auprc']:.4f}  n_eval={n_eval}  "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)

    # Aggregate if all folds present
    fold_files = sorted(OUT_DIR.glob("fold_*.json"))
    if len(fold_files) == N_FOLDS:
        au = [json.load(open(ff))["macro_auroc"] for ff in fold_files]
        ap = [json.load(open(ff))["macro_auprc"] for ff in fold_files]
        summary = {
            "cell": "MolFormer fine-tuned + single-task",
            "macro_auroc_mean": float(np.mean(au)),
            "macro_auroc_std": float(np.std(au)),
            "macro_auprc_mean": float(np.mean(ap)),
            "macro_auprc_std": float(np.std(ap)),
            "per_fold_auroc": au,
            "per_fold_auprc": ap,
        }
        (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2),
                                              encoding="utf-8")
        print(f"\n=== SINGLE-TASK FINE-TUNED MolFormer ===", flush=True)
        print(f"macro AUROC {summary['macro_auroc_mean']:.4f} "
              f"+/- {summary['macro_auroc_std']:.4f}", flush=True)
        print(f"macro AUPRC {summary['macro_auprc_mean']:.4f} "
              f"+/- {summary['macro_auprc_std']:.4f}", flush=True)


if __name__ == "__main__":
    main()
