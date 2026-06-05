"""Task 25 — matched frozen MolFormer cells for a clean 2x2.

The Task-22 frozen cells used a different downstream recipe (200-epoch
AdamW lr 1e-3, z-scored features) than the fine-tuned cells (50-epoch
2-stage lr 3e-5). That confounds the frozen-vs-fine-tuned contrast with a
recipe change. This script recomputes the two frozen MolFormer cells with
the *same* recipe as the fine-tuned cells (Tasks 09 / 23) — 50 epochs,
LR 3e-5, cosine schedule, identical head architecture, raw [CLS] — so the
only thing that differs across the MolFormer 2x2 is whether the backbone
is updated.

Frozen backbone => [CLS] is fixed => extract embeddings once, then train
heads on the cached 768-d vectors (fast).

Cells produced:
  MolFormer frozen + multi-task   (MultiTaskHead, masked BCE)
  MolFormer frozen + single-task  (one head per endpoint)

Run:  python d:/PFas/plan_b/scripts/25_frozen_matched_cells.py
Output: outputs/frozen_matched/results.json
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
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels, MultiTaskHead, masked_bce_loss  # noqa: E402
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUT_DIR = PROJECT / "plan_b/outputs/frozen_matched"
BACKBONE = "ibm/MoLFormer-XL-both-10pct"

SEED = 42
N_FOLDS = 5
MAX_LEN = 202
N_EPOCHS = 50          # matches Tasks 09 / 23
LR = 3.0e-5            # matches Tasks 09 / 23
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
HEAD_HIDDEN = 512
HEAD_DROPOUT = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


class STHead(nn.Module):
    """Single-task head matching SingleTaskHead's head (768->512->1)."""

    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(in_dim, HEAD_HIDDEN),
            nn.GELU(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HEAD_HIDDEN, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def fold_macro(y, scores, mask):
    K = y.shape[1]
    au, ap = [], []
    for k in range(K):
        mk = mask[:, k] > 0
        if mk.sum() < 5 or len(np.unique(y[mk, k])) < 2:
            au.append(np.nan); ap.append(np.nan); continue
        au.append(roc_auc_score(y[mk, k], scores[mk, k]))
        ap.append(average_precision_score(y[mk, k], scores[mk, k]))
    return np.nanmean(au), np.nanmean(ap)


BATCH = 16   # mini-batch, matching Tasks 09 / 23


def train_mt(Xtr, Ytr, Mtr, Xva, K):
    torch.manual_seed(SEED)
    model = MultiTaskHead(Xtr.shape[1], K, head_hidden=HEAD_HIDDEN,
                          head_dropout=HEAD_DROPOUT).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n = len(Xtr)
    spe = max(1, (n + BATCH - 1) // BATCH)
    total = spe * N_EPOCHS
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP_RATIO * total), total)
    xt = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(Ytr, dtype=torch.float32, device=DEVICE)
    mt = torch.tensor(Mtr, dtype=torch.float32, device=DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    model.train()
    for _ in range(N_EPOCHS):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = masked_bce_loss(model(xt[b]), yt[b], mt[b])
            loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xva, dtype=torch.float32,
                                  device=DEVICE)).cpu().numpy()


def train_st(Xtr, ytr, Xva):
    torch.manual_seed(SEED)
    model = STHead(Xtr.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n = len(Xtr)
    spe = max(1, (n + BATCH - 1) // BATCH)
    total = spe * N_EPOCHS
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP_RATIO * total), total)
    xt = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(ytr, dtype=torch.float32, device=DEVICE)
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    model.train()
    for _ in range(N_EPOCHS):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            b = perm[i:i + BATCH]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xt[b]), yt[b])
            loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xva, dtype=torch.float32,
                                  device=DEVICE)).cpu().numpy()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT)
    smiles = df["smiles"].astype(str).tolist()
    K = len(endpoint_ids)
    Yraw = df[endpoint_ids].to_numpy().astype(np.float32)
    mask = (Yraw >= 0).astype(np.float32)
    Y = np.where(mask > 0, Yraw, 0.0).astype(np.float32)
    splits = list(ScaffoldKFold(n_folds=N_FOLDS, seed=SEED).split(smiles))

    # Extract frozen off-the-shelf [CLS] embeddings once.
    print("extracting frozen MolFormer [CLS] ...", flush=True)
    tok = AutoTokenizer.from_pretrained(BACKBONE, trust_remote_code=True)
    bb = AutoModel.from_pretrained(BACKBONE, trust_remote_code=True).to(DEVICE).eval()
    cls = []
    with torch.no_grad():
        for i in range(0, len(smiles), 64):
            enc = tok(smiles[i:i + 64], truncation=True, padding="max_length",
                      max_length=MAX_LEN, return_tensors="pt").to(DEVICE)
            out = bb(input_ids=enc["input_ids"],
                     attention_mask=enc["attention_mask"])
            last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            cls.append(last[:, 0, :].float().cpu().numpy())
    cls = np.concatenate(cls, axis=0)
    del bb
    if DEVICE == "cuda":
        torch.cuda.empty_cache()

    grid = {}
    for paradigm in ("multitask", "singletask"):
        name = f"MolFormerCLS_matched+{paradigm}"
        au_f, ap_f = [], []
        t0 = time.time()
        for f, (tr, va) in enumerate(splits):
            if paradigm == "multitask":
                Ytr = np.where(mask[tr] > 0, Y[tr], 0.0).astype(np.float32)
                scores = train_mt(cls[tr], Ytr, mask[tr].astype(np.float32),
                                  cls[va], K)
            else:
                scores = np.full((len(va), K), np.nan, dtype=np.float32)
                for k in range(K):
                    trk = tr[mask[tr, k] > 0]
                    vak = mask[va, k] > 0
                    if len(trk) < 10 or len(np.unique(Y[trk, k])) < 2:
                        continue
                    pred = train_st(cls[trk], Y[trk, k], cls[va])
                    scores[vak, k] = pred[vak]
            a, p = fold_macro(Y[va], scores, mask[va])
            au_f.append(a); ap_f.append(p)
        grid[name] = {
            "macro_auroc_mean": float(np.mean(au_f)),
            "macro_auroc_std": float(np.std(au_f)),
            "macro_auprc_mean": float(np.mean(ap_f)),
            "macro_auprc_std": float(np.std(ap_f)),
            "per_fold_auroc": au_f,
        }
        print(f"{name}: AUROC {np.mean(au_f):.4f} +/- {np.std(au_f):.4f}  "
              f"AUPRC {np.mean(ap_f):.4f}  ({time.time()-t0:.0f}s)", flush=True)

    (OUT_DIR / "results.json").write_text(json.dumps(grid, indent=2),
                                          encoding="utf-8")
    print(f"\nwrote {OUT_DIR / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
