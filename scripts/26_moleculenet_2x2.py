"""Task 26 — does the fine-tuning x multi-task synergy generalize?

Replicates the matched MolFormer 2x2 (Tasks 23/25) on MoleculeNet multi-task
benchmarks (Tox21, SIDER, ClinTox). Same four cells, same matched recipe:
  {backbone frozen, fine-tuned} x {single-task, multi-task}.
If the PFAS finding -- multi-task gives no benefit on a frozen backbone but
helps once fine-tuned (positive fine-tuning x paradigm interaction) --
reproduces here, it is a general property of chemical foundation-model
adaptation, not a PFAS quirk.

Backbone configurable (MolFormer-XL by default; --backbone for ChemBERTa-2).

Run:
  python d:/PFas/plan_b/scripts/26_moleculenet_2x2.py --dataset tox21 --folds 3
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from transformers import (AutoModel, AutoTokenizer,
                          get_cosine_schedule_with_warmup)

# --- cuSOLVER QR workaround -------------------------------------------------
# MolFormer's linear attention regenerates orthogonal random features via
# torch.linalg.qr on *every* forward step while training. On RTX 5090 / CUDA
# 13.1 the cuSOLVER QR path throws CUSOLVER_STATUS_INTERNAL_ERROR under bf16
# autocast (the frozen cells dodge it because CLS extraction runs once in
# eval). The QR blocks here are tiny (query_size x query_size), so routing
# them through CPU float32 is free in practice and fully deterministic.
try:
    torch.backends.cuda.preferred_linalg_library("magma")  # type: ignore[attr-defined]
except Exception:
    pass

_ORIG_QR = torch.linalg.qr
_QR_FORCE_CPU = [False]  # flips True after the first cuSOLVER failure


def _safe_qr(A, *args, **kwargs):
    if A.is_cuda:
        dev, dt = A.device, A.dtype
        if not _QR_FORCE_CPU[0]:
            try:
                return _ORIG_QR(A, *args, **kwargs)
            except RuntimeError:
                _QR_FORCE_CPU[0] = True  # cuSOLVER unusable — go CPU for good
        Q, R = _ORIG_QR(A.float().cpu(), *args, **kwargs)
        return Q.to(device=dev, dtype=dt), R.to(device=dev, dtype=dt)
    return _ORIG_QR(A, *args, **kwargs)


torch.linalg.qr = _safe_qr  # type: ignore[assignment]
# ----------------------------------------------------------------------------

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import MultiTaskHead, masked_bce_loss  # noqa: E402
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402

MOLNET = PROJECT / "datasets/moleculenet"
OUT_ROOT = PROJECT / "plan_b/outputs/moleculenet_2x2"

HEAD_HIDDEN = 512
HEAD_DROPOUT = 0.1
LR = 3.0e-5
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
BATCH = 16
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def load_dataset(name):
    """Return (smiles list, label matrix [-1 = missing], task names)."""
    f = MOLNET / f"{name}.csv.gz"
    df = pd.read_csv(f)
    df.columns = [c.strip() for c in df.columns]
    smi_col = "smiles" if "smiles" in df.columns else df.columns[-1]
    drop = {smi_col, "mol_id"}
    task_cols = [c for c in df.columns if c not in drop]
    smiles = df[smi_col].astype(str).tolist()
    Y = df[task_cols].apply(pd.to_numeric, errors="coerce").to_numpy()
    Y = np.where(np.isnan(Y), -1.0, Y).astype(np.float32)
    return smiles, Y, task_cols


def valid_smiles_mask(smiles):
    from rdkit import Chem
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")
    return np.array([Chem.MolFromSmiles(s) is not None for s in smiles])


class STHead(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(HEAD_DROPOUT), nn.Linear(in_dim, HEAD_HIDDEN),
            nn.GELU(), nn.Dropout(HEAD_DROPOUT), nn.Linear(HEAD_HIDDEN, 1))

    def forward(self, x):
        return self.net(x).squeeze(-1)


class FTSingle(nn.Module):
    def __init__(self, backbone):
        super().__init__()
        self.backbone = backbone
        self.head = STHead(backbone.config.hidden_size)

    def set_bb_grad(self, on):
        for p in self.backbone.parameters():
            p.requires_grad = on

    def forward(self, ids, am):
        out = self.backbone(input_ids=ids, attention_mask=am)
        last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return self.head(last[:, 0, :])


class FTMulti(nn.Module):
    def __init__(self, backbone, K):
        super().__init__()
        self.backbone = backbone
        self.head = MultiTaskHead(backbone.config.hidden_size, K,
                                  head_hidden=HEAD_HIDDEN, head_dropout=HEAD_DROPOUT)

    def set_bb_grad(self, on):
        for p in self.backbone.parameters():
            p.requires_grad = on

    def forward(self, ids, am):
        out = self.backbone(input_ids=ids, attention_mask=am)
        last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return self.head(last[:, 0, :])


def macro(Y, scores, mask):
    au, ap = [], []
    for k in range(Y.shape[1]):
        mk = mask[:, k] > 0
        if mk.sum() < 5 or len(np.unique(Y[mk, k])) < 2:
            continue
        au.append(roc_auc_score(Y[mk, k], scores[mk, k]))
        ap.append(average_precision_score(Y[mk, k], scores[mk, k]))
    return (np.nanmean(au) if au else np.nan,
            np.nanmean(ap) if ap else np.nan)


def head_epochs(seed):
    return 30


def train_head_mt(X, Y, M, Xva, K, epochs, seed):
    torch.manual_seed(seed)
    model = MultiTaskHead(X.shape[1], K, head_hidden=HEAD_HIDDEN,
                          head_dropout=HEAD_DROPOUT).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n = len(X); spe = max(1, (n + BATCH - 1)//BATCH); tot = spe*epochs
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP_RATIO*tot), tot)
    xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(Y, dtype=torch.float32, device=DEVICE)
    mt = torch.tensor(M, dtype=torch.float32, device=DEVICE)
    gen = torch.Generator().manual_seed(seed); model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            b = perm[i:i+BATCH]; opt.zero_grad()
            loss = masked_bce_loss(model(xt[b]), yt[b], mt[b])
            loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xva, dtype=torch.float32, device=DEVICE)).cpu().numpy()


def train_head_st(X, y, Xva, epochs, seed):
    torch.manual_seed(seed)
    model = STHead(X.shape[1]).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    n = len(X); spe = max(1, (n+BATCH-1)//BATCH); tot = spe*epochs
    sched = get_cosine_schedule_with_warmup(opt, int(WARMUP_RATIO*tot), tot)
    xt = torch.tensor(X, dtype=torch.float32, device=DEVICE)
    yt = torch.tensor(y, dtype=torch.float32, device=DEVICE)
    gen = torch.Generator().manual_seed(seed); model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            b = perm[i:i+BATCH]; opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(model(xt[b]), yt[b])
            loss.backward(); opt.step(); sched.step()
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(Xva, dtype=torch.float32, device=DEVICE)).cpu().numpy()


def finetune(model, ids_tr, am_tr, y_tr, ids_va, am_va, epochs, freeze_first, seed,
             multitask=False, M_tr=None):
    model.set_bb_grad(False)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR, weight_decay=WEIGHT_DECAY)
    n = len(ids_tr); spe = max(1, (n+BATCH-1)//BATCH); tot = spe*epochs
    warm = int(WARMUP_RATIO*tot)
    sched = get_cosine_schedule_with_warmup(opt, warm, tot)
    yt = torch.tensor(y_tr, dtype=torch.float32, device=DEVICE)
    mt = torch.tensor(M_tr, dtype=torch.float32, device=DEVICE) if multitask else None
    gen = torch.Generator().manual_seed(seed); step = 0
    for ep in range(epochs):
        if ep == freeze_first:
            model.set_bb_grad(True)
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
            sched = get_cosine_schedule_with_warmup(opt, warm, tot-step)
        model.train()
        perm = torch.randperm(n, generator=gen)
        for i in range(0, n, BATCH):
            b = perm[i:i+BATCH]
            opt.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logit = model(ids_tr[b], am_tr[b])
                if multitask:
                    loss = masked_bce_loss(logit, yt[b], mt[b])
                else:
                    loss = F.binary_cross_entropy_with_logits(logit, yt[b])
            loss.backward(); opt.step(); sched.step(); step += 1
    model.eval()
    out = []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(ids_va), 64):
            out.append(model(ids_va[i:i+64], am_va[i:i+64]).float().cpu().numpy())
    return np.concatenate(out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--backbone", default="ibm/MoLFormer-XL-both-10pct")
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--freeze-first", type=int, default=3)
    p.add_argument("--max-len", type=int, default=202)
    p.add_argument("--out-suffix", default="",
                   help="appended to the output dir tag; use to keep a "
                        "full-budget (50/5) rerun separate from the 30/3 run")
    args = p.parse_args()

    tag = args.dataset + ("" if "MoLFormer" in args.backbone else "_chemberta")
    tag += args.out_suffix
    out_dir = OUT_ROOT / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"dataset={args.dataset} backbone={args.backbone} device={DEVICE}", flush=True)

    smiles, Y, tasks = load_dataset(args.dataset)
    vm = valid_smiles_mask(smiles)
    smiles = [s for s, v in zip(smiles, vm) if v]
    Y = Y[vm]
    mask = (Y >= 0).astype(np.float32)
    Yb = np.where(mask > 0, Y, 0.0).astype(np.float32)
    K = len(tasks)
    print(f"{len(smiles)} mols x {K} tasks (valid SMILES)", flush=True)

    splits = list(ScaffoldKFold(n_folds=args.folds, seed=42).split(smiles))

    tok = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=True)
    enc = tok(smiles, truncation=True, padding="max_length",
              max_length=args.max_len, return_tensors="pt")
    all_ids = enc["input_ids"].to(DEVICE); all_am = enc["attention_mask"].to(DEVICE)

    backbone = AutoModel.from_pretrained(args.backbone, trust_remote_code=True).to(DEVICE)
    pristine = {k: v.detach().clone() for k, v in backbone.state_dict().items()}

    # cached [CLS] from off-the-shelf backbone (frozen cells)
    backbone.eval()
    cls = []
    with torch.no_grad():
        for i in range(0, len(smiles), 64):
            out = backbone(input_ids=all_ids[i:i+64], attention_mask=all_am[i:i+64])
            last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            cls.append(last[:, 0, :].float().cpu().numpy())
    cls = np.concatenate(cls, axis=0)

    cells = {}
    for cell in ["frozen_single", "frozen_multi", "ft_single", "ft_multi"]:
        cf = out_dir / f"{cell}.json"
        if cf.exists():
            cells[cell] = json.load(open(cf)); print(f"  {cell} cached", flush=True)
            continue
        au_f, ap_f = [], []
        t0 = time.time()
        for fi, (tr, va) in enumerate(splits):
            if cell == "frozen_multi":
                Ytr = np.where(mask[tr] > 0, Yb[tr], 0).astype(np.float32)
                sc = train_head_mt(cls[tr], Ytr, mask[tr], cls[va], K, args.epochs, 42)
            elif cell == "frozen_single":
                sc = np.full((len(va), K), np.nan, np.float32)
                for k in range(K):
                    trk = tr[mask[tr, k] > 0]; vak = mask[va, k] > 0
                    if len(trk) < 10 or len(np.unique(Yb[trk, k])) < 2:
                        continue
                    sc[vak, k] = train_head_st(cls[trk], Yb[trk, k], cls[va], args.epochs, 42)[vak]
            elif cell == "ft_multi":
                backbone.load_state_dict(pristine)
                model = FTMulti(backbone, K).to(DEVICE)
                Ytr = np.where(mask[tr] > 0, Yb[tr], 0).astype(np.float32)
                sc = finetune(model, all_ids[tr], all_am[tr], Ytr,
                              all_ids[va], all_am[va], args.epochs, args.freeze_first,
                              42, multitask=True, M_tr=mask[tr])
            else:  # ft_single
                sc = np.full((len(va), K), np.nan, np.float32)
                for k in range(K):
                    trk = tr[mask[tr, k] > 0]; vak = mask[va, k] > 0
                    if len(trk) < 10 or len(np.unique(Yb[trk, k])) < 2:
                        continue
                    backbone.load_state_dict(pristine)
                    model = FTSingle(backbone).to(DEVICE)
                    pred = finetune(model, all_ids[trk], all_am[trk], Yb[trk, k],
                                    all_ids[va], all_am[va], args.epochs,
                                    args.freeze_first, 42)
                    sc[vak, k] = pred[vak]
            a, pr = macro(Yb[va], sc, mask[va])
            au_f.append(float(a)); ap_f.append(float(pr))
            print(f"  [{cell}] fold {fi}: AUROC {a:.4f}  AUPRC {pr:.4f}", flush=True)
        cells[cell] = {"macro_auroc_mean": float(np.mean(au_f)),
                       "macro_auroc_std": float(np.std(au_f)),
                       "per_fold_auroc": au_f,
                       "macro_auprc_mean": float(np.mean(ap_f)),
                       "macro_auprc_std": float(np.std(ap_f)),
                       "per_fold_auprc": ap_f}
        json.dump(cells[cell], open(cf, "w"), indent=2)
        print(f"  [{cell}] DONE AUROC {np.mean(au_f):.4f} ({(time.time()-t0)/60:.1f} min)", flush=True)

    fzs = cells["frozen_single"]["macro_auroc_mean"]
    fzm = cells["frozen_multi"]["macro_auroc_mean"]
    fts = cells["ft_single"]["macro_auroc_mean"]
    ftm = cells["ft_multi"]["macro_auroc_mean"]
    summary = {
        "dataset": args.dataset, "backbone": args.backbone, "n_tasks": K,
        "epochs": args.epochs, "freeze_first": args.freeze_first,
        "grid": {"frozen_single": fzs, "frozen_multi": fzm,
                 "ft_single": fts, "ft_multi": ftm},
        "grid_auprc": {"frozen_single": cells["frozen_single"]["macro_auprc_mean"],
                       "frozen_multi": cells["frozen_multi"]["macro_auprc_mean"],
                       "ft_single": cells["ft_single"]["macro_auprc_mean"],
                       "ft_multi": cells["ft_multi"]["macro_auprc_mean"]},
        "paradigm_frozen": fzm - fzs, "paradigm_ft": ftm - fts,
        "finetuning_single": fts - fzs, "finetuning_multi": ftm - fzm,
        "interaction": (ftm - fts) - (fzm - fzs),
    }
    json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
    print(f"\n=== {args.dataset} 2x2 (macro AUROC) ===", flush=True)
    print(f"  frozen     single {fzs:.3f}  multi {fzm:.3f}  (paradigm {fzm-fzs:+.3f})", flush=True)
    print(f"  fine-tuned single {fts:.3f}  multi {ftm:.3f}  (paradigm {ftm-fts:+.3f})", flush=True)
    print(f"  interaction {summary['interaction']:+.3f}", flush=True)


if __name__ == "__main__":
    main()
