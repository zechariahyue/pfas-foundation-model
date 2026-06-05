"""Stage-1: domain-adaptive pretraining of MolFormer on PFASSTRUCT SMILES.

Continues MLM pretraining of `ibm/MoLFormer-XL-both-10pct` on the QC-L1+L2
slice of PFASSTRUCT V6 (~12k high-confidence PFAS structures). Output
checkpoints land under `plan_b/outputs/molformer_pfas_da/`.

Runs:
    # full overnight run (~12 GPU-h on RTX 5090)
    python d:/PFas/plan_b/scripts/05_stage1_pretrain_molformer.py

    # 100-step throughput probe (use to plan the full job)
    python d:/PFas/plan_b/scripts/05_stage1_pretrain_molformer.py --probe

    # custom config
    python d:/PFas/plan_b/scripts/05_stage1_pretrain_molformer.py --config <path>
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import torch
import yaml
from datasets import Dataset
from transformers import (
    AutoModelForMaskedLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_smiles_corpus(cfg: dict) -> tuple[Dataset, Dataset]:
    csv_path = Path(cfg["data"]["pfasstruct_csv"])
    df = pd.read_csv(csv_path, low_memory=False)
    df.columns = [c.replace("﻿", "") for c in df.columns]
    smi_col = cfg["data"]["smiles_column"]

    qc_keep = set(int(x) for x in cfg["data"]["qc_levels_to_include"])
    df = df[df["QC Level"].isin(qc_keep)].copy()
    df = df.dropna(subset=[smi_col])

    if cfg["data"].get("drop_unparseable", True):
        from rdkit import Chem, RDLogger
        RDLogger.DisableLog("rdApp.*")
        keep = df[smi_col].apply(lambda s: Chem.MolFromSmiles(str(s)) is not None)
        df = df[keep]

    smiles = df[smi_col].astype(str).tolist()
    print(f"corpus: {len(smiles):,} PFAS SMILES (QC levels {sorted(qc_keep)})",
          flush=True)

    val_frac = float(cfg["data"]["validation_fraction"])
    seed = int(cfg["data"]["validation_split_seed"])
    n_val = max(1, int(len(smiles) * val_frac))

    import random
    rng = random.Random(seed)
    indices = list(range(len(smiles)))
    rng.shuffle(indices)
    val_idx = set(indices[:n_val])
    train_smi = [s for i, s in enumerate(smiles) if i not in val_idx]
    val_smi = [smiles[i] for i in indices[:n_val]]

    print(f"split: {len(train_smi):,} train  /  {len(val_smi):,} val", flush=True)
    return (Dataset.from_dict({"smiles": train_smi}),
            Dataset.from_dict({"smiles": val_smi}))


def tokenise_dataset(ds: Dataset, tokenizer, max_length: int) -> Dataset:
    def _enc(batch):
        return tokenizer(
            batch["smiles"],
            truncation=True,
            padding="max_length",
            max_length=max_length,
        )
    return ds.map(_enc, batched=True, remove_columns=["smiles"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path,
                        default=Path(r"d:/PFas/plan_b/configs/pretrain_v0.yaml"))
    parser.add_argument("--probe", action="store_true",
                        help="Run only 100 steps to estimate throughput.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    print(f"loaded config: {args.config}", flush=True)
    print(f"GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}",
          flush=True)

    print("loading tokenizer + model ...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model"]["base"],
        trust_remote_code=cfg["model"].get("trust_remote_code", True),
    )
    model = AutoModelForMaskedLM.from_pretrained(
        cfg["model"]["base"],
        trust_remote_code=cfg["model"].get("trust_remote_code", True),
    )
    print(f"params: {sum(p.numel() for p in model.parameters())/1e6:.1f} M",
          flush=True)

    train_ds, val_ds = build_smiles_corpus(cfg)
    print("tokenising ...", flush=True)
    train_ds = tokenise_dataset(train_ds, tokenizer, cfg["model"]["max_length"])
    val_ds = tokenise_dataset(val_ds, tokenizer, cfg["model"]["max_length"])

    collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=True,
        mlm_probability=cfg["mlm"]["mlm_probability"],
    )

    train_cfg = cfg["training"]
    if args.probe:
        train_cfg = {
            **train_cfg,
            "max_steps": 100,
            "num_train_epochs": -1,
            "save_steps": 1000,  # don't save during probe
            "eval_steps": 50,
            "logging_steps": 5,
            "output_dir": train_cfg["output_dir"] + "_probe",
        }
        print("PROBE MODE: 100 steps only", flush=True)

    args_kw = dict(
        output_dir=train_cfg["output_dir"],
        num_train_epochs=train_cfg.get("num_train_epochs", 30) if "max_steps" not in train_cfg else 1,
        per_device_train_batch_size=train_cfg["per_device_train_batch_size"],
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=train_cfg["gradient_accumulation_steps"],
        learning_rate=train_cfg["learning_rate"],
        weight_decay=train_cfg["weight_decay"],
        warmup_ratio=train_cfg["warmup_ratio"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        fp16=train_cfg.get("fp16", False),
        bf16=train_cfg.get("bf16", True),
        gradient_checkpointing=train_cfg.get("gradient_checkpointing", False),
        logging_steps=train_cfg["logging_steps"],
        save_steps=train_cfg["save_steps"],
        save_total_limit=train_cfg["save_total_limit"],
        eval_steps=train_cfg["eval_steps"],
        eval_strategy=train_cfg["eval_strategy"],
        load_best_model_at_end=train_cfg.get("load_best_model_at_end", True) and not args.probe,
        metric_for_best_model=train_cfg.get("metric_for_best_model", "eval_loss"),
        greater_is_better=train_cfg.get("greater_is_better", False),
        report_to=train_cfg.get("report_to", "none"),
        dataloader_num_workers=train_cfg.get("dataloader_num_workers", 0),
        seed=train_cfg.get("seed", 42),
    )
    if "max_steps" in train_cfg:
        args_kw["max_steps"] = train_cfg["max_steps"]

    training_args = TrainingArguments(**args_kw)

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collator,
        tokenizer=tokenizer,
    )

    started = time.time()
    print("starting training ...", flush=True)
    trainer.train()
    elapsed = time.time() - started

    if args.probe:
        steps = train_cfg["max_steps"]
        eff_batch = (
            train_cfg["per_device_train_batch_size"]
            * train_cfg["gradient_accumulation_steps"]
        )
        approx_steps_per_epoch = max(1, len(train_ds) // eff_batch)
        full_steps = approx_steps_per_epoch * cfg["training"]["num_train_epochs"]
        print(f"\nPROBE complete: {steps} steps in {elapsed:.1f} s "
              f"({steps/elapsed:.2f} steps/s)", flush=True)
        print(f"approx full-run: {full_steps:,} steps -> "
              f"{full_steps / (steps / elapsed) / 3600:.1f} GPU-hours",
              flush=True)
    else:
        print(f"\ntraining complete in {elapsed/3600:.1f} GPU-hours",
              flush=True)
        trainer.save_model(training_args.output_dir + "/final")
        tokenizer.save_pretrained(training_args.output_dir + "/final")
        print(f"saved final model to {training_args.output_dir}/final",
              flush=True)


if __name__ == "__main__":
    main()
