# A Chemical Foundation Model Benchmark for PFAS Bioactivity Prediction

Code and reproduction scripts for the manuscript:

> **A Chemical Foundation Model Benchmark for PFAS Bioactivity Prediction:
> Multi-Task Fine-Tuning Beats Fingerprint Baselines, PFAS Domain Pretraining Does Not Help**
> Y. Zhu, Q. Liu. (Submitted to *Environmental Science & Technology*.)

This repository contains the full pipeline behind the paper: a multi-task hazard
predictor built on the [MolFormer-XL](https://huggingface.co/ibm/MoLFormer-XL-both-10pct)
chemical foundation model, evaluated across 156 ToxCast endpoints under
cluster-out cross-validation, plus the factorial ablation, conformal calibration,
external soil-water *K*<sub>d</sub> transfer test, and MoleculeNet generalization study.

## Key findings

- **Off-the-shelf MolFormer + multi-task fine-tuning** beats Morgan+XGBoost on
  **155/156** endpoints (macro AUROC 0.76 vs 0.58).
- **PFAS domain-adaptation pretraining is a publishable negative result** — it
  neither helps nor hurts beyond MolFormer's existing chemistry coverage.
- **Fine-tuning × multi-task is synergistic**: multi-task gives no benefit on a
  frozen backbone (interaction +0.089). This synergy is *backbone-dependent*.
- A methodological contribution: **automatic Murcko→Tanimoto-Butina fallback**
  for cluster-out CV, needed because 89% of PFAS have empty Murcko scaffolds.

See [`docs/REPRODUCE.md`](docs/REPRODUCE.md) for the table/figure → script map.

## Repository layout

```
pfas-foundation-model/
├── README.md
├── pyproject.toml            # pinned dependencies (pip install -e .)
├── LICENSE                   # MIT
├── CITATION.cff
├── .gitignore
├── docs/
│   ├── REPRODUCE.md          # paper table/figure → script mapping
│   └── DATA.md               # data sources + download instructions
├── src/pfas_b/               # importable package
│   ├── scaffold_split.py     # ScaffoldKFold + ButinaKFold auto-fallback
│   ├── baselines.py          # Morgan-FP + RF/XGBoost runners
│   ├── multitask.py          # multi-task model + masked-BCE loss
│   ├── subfamilies.py        # rule-based PFAS subfamily classifier
│   └── graph_gnn.py          # from-scratch GINE MPNN baseline
├── scripts/                  # 33 numbered, idempotent, resumable scripts
└── configs/                  # YAML configs for pretrain / finetune / endpoints
```

> **Note.** Raw datasets (`data_cache/`, ~276 MB), trained checkpoints, and result
> artifacts (`outputs/`, ~3.6 GB) are **not** committed. They are regenerable from
> the scripts; see [`docs/DATA.md`](docs/DATA.md) for the public data sources.

## Quick start

```bash
# Python 3.10–3.12, CUDA GPU recommended (paper used a single RTX 5090, 32 GB)
git clone <repo-url> && cd pfas-foundation-model
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\activate on Windows
pip install -e .

# 1. smoke-test the environment and data paths
python scripts/01_data_smoke_test.py

# 2. extract invitroDB v4.3 → parquet (~8 min, see docs/DATA.md for the dump)
python scripts/02_invitrodb_extract.py

# 3. tree baselines (CPU, ~5 min)
python scripts/16_baseline_xgb_sweep.py

# 4. multi-task fine-tune, single fold (~0.6 min on RTX 5090)
python scripts/09_stage2_multitask_finetune.py \
       --config configs/finetune_v0_no_da.yaml --fold 0
```

All scripts are idempotent and resumable.

## Hardware / environment used in the paper

| Item | Detail |
|---|---|
| GPU | NVIDIA RTX 5090, 32 GB VRAM, CUDA 13.1 |
| Python | 3.11.9 |
| Key pkgs | torch 2.9.0+cu128, transformers 4.57.6, rdkit 2026.03.1, xgboost 3.2, mapie 1.4 |

> **GPU note.** On RTX 5090 / CUDA 13.1, MolFormer's linear-attention `torch.linalg.qr`
> call throws `CUSOLVER_STATUS_INTERNAL_ERROR` under bf16 autocast. `scripts/26`
> ships a sticky CPU-float32 QR fallback (`_safe_qr`) that is required for all
> MolFormer fine-tuning on this hardware.

## License

MIT — see [`LICENSE`](LICENSE). Third-party data (ToxCast, PFASSTRUCT, MolFormer-XL,
Fabregat-Palau *K*<sub>d</sub>) retain their own licenses; see `docs/DATA.md`.
