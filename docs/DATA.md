# Data sources & availability

No raw data, checkpoints, or result artifacts are committed to this repository
(`data_cache/` ≈ 276 MB, `outputs/` ≈ 3.6 GB). Everything is regenerable from
public sources with the scripts in `scripts/`. Expected on-disk layout after
download (paths are configured in `src/pfas_b/__init__.py`):

```
data_cache/
├── invitrodb/            # 7 parquets from the invitroDB v4.3 stream-parse
├── toxcast_pfas/         # 156 per-endpoint labels.csv
└── published_endpoints/  # external endpoint harvests (Kd, etc.)
```

## Public datasets used

| Dataset | Source | Used for | License |
|---|---|---|---|
| **ToxCast / Tox21 invitroDB v4.3** | U.S. EPA CompTox dashboard (MySQL dump) | 156 bioactivity endpoints (labels) | U.S. Public Domain |
| **PFASSTRUCT V6** (21,028 PFAS SMILES + DTXSID) | U.S. EPA CompTox | PFAS structure list / subfamilies | U.S. Public Domain |
| **MolFormer-XL** `ibm/MoLFormer-XL-both-10pct` | Hugging Face Hub | foundation-model backbone | Apache-2.0 (check model card) |
| **ChemBERTa-2** `DeepChem/ChemBERTa-77M-MLM` | Hugging Face Hub | backbone-axis replication | MIT |
| **Soil-water *K*<sub>d</sub>** (42 PFAS, 1,207 rows) | Fabregat-Palau et al. 2025, figshare SI | external transfer test | per-paper SI license |
| **MoleculeNet** (Tox21, SIDER, ClinTox) | MoleculeNet / DeepChem | factorial generalization | MIT |

## Download / regeneration steps

1. **invitroDB v4.3** — download the MariaDB dump from the EPA CompTox
   downloads page, place it where `scripts/02_invitrodb_extract.py` expects it
   (see the path constant at the top of that script), then run:
   ```bash
   python scripts/02_invitrodb_extract.py    # stream-parse → parquet, ~8 min
   ```
   No MySQL/Postgres install needed — it parses the dump in pure Python.

2. **PFASSTRUCT V6** — download the CSV from CompTox; point the PFAS-list path
   constant in `src/pfas_b/__init__.py` at it.

3. **Backbone checkpoints** — pulled automatically from the HF Hub on first run
   of the Stage-1/Stage-2 scripts (`transformers` cache).

4. **External *K*<sub>d</sub>** — auto-harvested:
   ```bash
   python scripts/20_harvest_xie_fabregat_kd.py
   ```

5. **MoleculeNet** — downloaded by `scripts/26_moleculenet_2x2.py` on first run
   into `datasets/moleculenet/`.

## Reproducibility notes

- Splits are deterministic given the fixed Tanimoto-Butina cutoff (0.6) and seed;
  `scripts/33_make_si_tables.py` reproduces the Butina partition for the SI
  split-stability table without retraining.
- Per-fold variance is genuinely high (0.59–0.87 across 5 Butina folds); fold 3 is
  a UVCB-heavy adversarial cluster. Report all five folds, not just the mean.
