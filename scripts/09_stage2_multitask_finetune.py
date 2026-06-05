"""Stage-2: multi-task fine-tune of the domain-adapted MolFormer.

Trains a single model with one MLP head per endpoint. Loss is masked BCE —
only computed where (mol, endpoint) is labelled. Per-endpoint AUROC/AUPRC
is reported on the val fold.

Run:
    # 100-step probe
    python d:/PFas/plan_b/scripts/09_stage2_multitask_finetune.py --probe

    # Single fold (fold 0 of 5 — ~1 GPU-h on RTX 5090, useful for v0)
    python d:/PFas/plan_b/scripts/09_stage2_multitask_finetune.py --fold 0

    # Full 5-fold CV
    python d:/PFas/plan_b/scripts/09_stage2_multitask_finetune.py --all-folds
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))

from pfas_b.multitask import (  # noqa: E402
    MultiTaskMolFormer,
    MultiTaskSmilesDataset,
    load_multitask_labels,
    masked_bce_loss,
)
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402


def load_cfg(p: Path) -> dict:
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def resolve_backbone(cfg: dict) -> str:
    base = Path(cfg["model"]["base"])
    if base.exists() and any(base.iterdir()):
        return str(base)
    fb = cfg["model"].get("fallback_base")
    print(f"[note] {base} not found, falling back to {fb}", flush=True)
    return fb


def evaluate(model, loader, device, n_endpoints: int,
             return_predictions: bool = False) -> dict:
    model.eval()
    logits_all, labels_all, mask_all = [], [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch["input_ids"].to(device)
            am = batch["attention_mask"].to(device)
            logits = model(ids, am)
            logits_all.append(logits.float().cpu().numpy())
            labels_all.append(batch["labels"].numpy())
            mask_all.append(batch["label_mask"].numpy())
    L = np.concatenate(logits_all, axis=0)
    Y = np.concatenate(labels_all, axis=0)
    M = np.concatenate(mask_all, axis=0)
    aurocs, auprcs, n_per_ep = [], [], []
    for k in range(n_endpoints):
        mk = M[:, k] > 0
        if mk.sum() < 5:
            aurocs.append(np.nan); auprcs.append(np.nan); n_per_ep.append(int(mk.sum()))
            continue
        y_t = Y[mk, k]
        y_s = L[mk, k]
        if len(np.unique(y_t)) < 2:
            aurocs.append(np.nan); auprcs.append(np.nan); n_per_ep.append(int(mk.sum()))
            continue
        aurocs.append(float(roc_auc_score(y_t, y_s)))
        auprcs.append(float(average_precision_score(y_t, y_s)))
        n_per_ep.append(int(mk.sum()))
    aurocs = np.array(aurocs)
    auprcs = np.array(auprcs)
    out = {
        "macro_auroc": float(np.nanmean(aurocs)),
        "macro_auprc": float(np.nanmean(auprcs)),
        "per_endpoint_auroc": aurocs.tolist(),
        "per_endpoint_auprc": auprcs.tolist(),
        "per_endpoint_n_val": n_per_ep,
    }
    if return_predictions:
        # logits, labels, label_mask all in (n_val, n_endpoints) shape
        out["raw_logits"] = L
        out["raw_labels"] = Y
        out["raw_label_mask"] = M
    return out


def train_fold(cfg: dict, fold: int, train_idx: np.ndarray,
               val_idx: np.ndarray, df: pd.DataFrame,
               endpoint_ids: list[str], probe: bool = False) -> dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"\n=== fold {fold}  train={len(train_idx)} val={len(val_idx)} "
          f"K={len(endpoint_ids)} device={device} ===", flush=True)

    backbone_path = resolve_backbone(cfg)
    tokenizer = AutoTokenizer.from_pretrained(
        backbone_path, trust_remote_code=cfg["model"].get("trust_remote_code", True)
    )
    backbone = AutoModel.from_pretrained(
        backbone_path, trust_remote_code=cfg["model"].get("trust_remote_code", True)
    )

    model = MultiTaskMolFormer(
        backbone=backbone,
        n_endpoints=len(endpoint_ids),
        head_hidden=cfg["model"]["head_hidden"],
        head_dropout=cfg["model"]["head_dropout"],
        pooling=cfg["model"]["pooling"],
    ).to(device)

    # Build label matrix
    smiles = df["smiles"].astype(str).tolist()
    Y = df[endpoint_ids].to_numpy()  # -1 means not labelled

    train_ds = MultiTaskSmilesDataset(
        [smiles[i] for i in train_idx], Y[train_idx], tokenizer,
        cfg["model"]["max_length"]
    )
    val_ds = MultiTaskSmilesDataset(
        [smiles[i] for i in val_idx], Y[val_idx], tokenizer,
        cfg["model"]["max_length"]
    )

    bs = cfg["training"]["per_device_train_batch_size"]
    eval_bs = cfg["training"]["per_device_eval_batch_size"]
    train_loader = DataLoader(train_ds, batch_size=bs, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=eval_bs, shuffle=False, num_workers=0)

    # Optim + sched
    n_epochs = 2 if probe else cfg["training"]["num_train_epochs"]
    grad_accum = cfg["training"]["gradient_accumulation_steps"]
    steps_per_epoch = math.ceil(len(train_loader) / grad_accum)
    total_steps = steps_per_epoch * n_epochs
    warmup_steps = int(cfg["training"]["warmup_ratio"] * total_steps)

    # Freeze backbone for the first N epochs
    freeze_first = cfg["training"]["freeze_backbone_first_n_epochs"]
    model.freeze_backbone(True)

    optim = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    sched = get_cosine_schedule_with_warmup(optim, warmup_steps, total_steps)

    scaler = torch.amp.GradScaler("cuda", enabled=False)  # bf16 doesn't need scaling

    history = {"train_loss": [], "val_macro_auroc": [], "val_macro_auprc": []}
    best_auroc = -1.0
    best_state = None
    step = 0
    for epoch in range(n_epochs):
        if epoch == freeze_first and freeze_first > 0:
            print(f"[epoch {epoch}] unfreezing backbone", flush=True)
            model.freeze_backbone(False)
            optim = torch.optim.AdamW(
                model.parameters(),
                lr=cfg["training"]["learning_rate"],
                weight_decay=cfg["training"]["weight_decay"],
            )
            sched = get_cosine_schedule_with_warmup(
                optim, warmup_steps, total_steps - step
            )

        model.train()
        epoch_losses = []
        optim.zero_grad()
        for i, batch in enumerate(train_loader):
            ids = batch["input_ids"].to(device, non_blocking=True)
            am = batch["attention_mask"].to(device, non_blocking=True)
            yb = batch["labels"].to(device, non_blocking=True)
            mb = batch["label_mask"].to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(ids, am)
                loss = masked_bce_loss(logits, yb, mb) / grad_accum
            loss.backward()
            epoch_losses.append(loss.item() * grad_accum)
            if (i + 1) % grad_accum == 0:
                optim.step()
                sched.step()
                optim.zero_grad()
                step += 1
                if probe and step >= 100:
                    break
            if probe and step >= 100:
                break
        if probe:
            print(f"[epoch {epoch}] probe-mode early break after {step} steps",
                  flush=True)
            break

        train_loss = float(np.mean(epoch_losses)) if epoch_losses else float("nan")
        eval_metrics = evaluate(model, val_loader, device, len(endpoint_ids),
                                return_predictions=True)
        history["train_loss"].append(train_loss)
        history["val_macro_auroc"].append(eval_metrics["macro_auroc"])
        history["val_macro_auprc"].append(eval_metrics["macro_auprc"])
        print(f"[epoch {epoch:>2}] train_loss={train_loss:.4f}  "
              f"val_macro_auroc={eval_metrics['macro_auroc']:.4f}  "
              f"val_macro_auprc={eval_metrics['macro_auprc']:.4f}", flush=True)
        if eval_metrics["macro_auroc"] > best_auroc:
            best_auroc = eval_metrics["macro_auroc"]
            # Detach raw arrays from eval_metrics so the JSON serialiser
            # doesn't try to dump them; we'll save them as .npz separately.
            raw_logits = eval_metrics.pop("raw_logits")
            raw_labels = eval_metrics.pop("raw_labels")
            raw_mask   = eval_metrics.pop("raw_label_mask")
            best_state = {
                "fold": fold,
                "epoch": epoch,
                "metrics": eval_metrics,
                "endpoint_ids": endpoint_ids,
                "_predictions": {
                    "logits": raw_logits, "labels": raw_labels,
                    "label_mask": raw_mask, "val_idx": val_idx,
                },
            }
        else:
            # Drop raw arrays from non-best evals to free memory
            eval_metrics.pop("raw_logits", None)
            eval_metrics.pop("raw_labels", None)
            eval_metrics.pop("raw_label_mask", None)

    # Final probe-mode evaluation if no eval done
    if probe and not history["val_macro_auroc"]:
        eval_metrics = evaluate(model, val_loader, device, len(endpoint_ids))
        best_state = {"fold": fold, "epoch": -1, "metrics": eval_metrics,
                      "endpoint_ids": endpoint_ids}

    # Persist best-epoch raw predictions next to fold_K.json for downstream
    # conformal calibration / few-shot analysis.
    if not probe and best_state is not None and "_predictions" in best_state:
        out_dir_full = Path(cfg["training"]["output_dir"])
        preds = best_state.pop("_predictions")
        np.savez_compressed(
            out_dir_full / f"fold_{fold}_predictions.npz",
            logits=preds["logits"],
            labels=preds["labels"],
            label_mask=preds["label_mask"],
            val_idx=preds["val_idx"],
            endpoint_ids=np.array(endpoint_ids),
        )

    return best_state or {"fold": fold, "metrics": None,
                           "endpoint_ids": endpoint_ids}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path,
                   default=PROJECT / "plan_b/configs/finetune_v0.yaml")
    p.add_argument("--probe", action="store_true")
    p.add_argument("--fold", type=int, default=0,
                   help="single fold index (default 0)")
    p.add_argument("--all-folds", action="store_true")
    p.add_argument("--max-train-mols", type=int, default=None,
                   help="Subsample training set to first N mols (after seed shuffle). "
                        "Used by Task 10 few-shot transfer curve.")
    p.add_argument("--out-suffix", type=str, default="",
                   help="Append to fold_K.json filename (e.g. '_n50').")
    args = p.parse_args()

    cfg = load_cfg(args.config)
    print(f"loaded config: {args.config}", flush=True)

    df, endpoint_ids = load_multitask_labels(
        Path(cfg["data"]["labels_dir"]),
        Path(cfg["data"]["pfasstruct_csv"]),
        endpoint_filter=cfg["data"].get("endpoint_filter", "aeid_"),
    )
    print(f"multitask matrix: {len(df):,} mols x {len(endpoint_ids)} endpoints",
          flush=True)

    splitter = ScaffoldKFold(
        n_folds=cfg["data"]["scaffold_split"]["n_folds"],
        seed=cfg["data"]["scaffold_split"]["seed"],
    )
    splits = list(splitter.split(df["smiles"].astype(str).tolist()))

    out_dir = Path(cfg["training"]["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    folds_to_run = list(range(len(splits))) if args.all_folds else [args.fold]
    started = time.time()
    all_results = []
    for f in folds_to_run:
        tr, va = splits[f]
        # Few-shot subsampling (deterministic per fold + seed)
        if args.max_train_mols is not None and args.max_train_mols < len(tr):
            sub_rng = np.random.default_rng(cfg["data"]["scaffold_split"]["seed"]
                                            + 1000 + f)
            tr = sub_rng.choice(tr, size=args.max_train_mols, replace=False)
            tr = np.sort(tr)
            print(f"  [few-shot] subsampled train to {len(tr)} mols", flush=True)
        result = train_fold(cfg, f, tr, va, df, endpoint_ids, probe=args.probe)
        all_results.append(result)
        suffix = args.out_suffix or ('_probe' if args.probe else '')
        out_path = out_dir / f"fold_{f}{suffix}.json"
        out_path.write_text(json.dumps(result, indent=2, default=float),
                             encoding="utf-8")
        print(f"wrote {out_path}", flush=True)

    elapsed = time.time() - started
    print(f"\ntotal wall-clock: {elapsed/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
