# Reproduction guide — paper table/figure → script map

Every numbered script writes to `outputs/` (git-ignored) and is idempotent.
Run them from the repo root with the virtualenv active. Stages that need a GPU
are marked **[GPU]**; the rest are CPU-only.

## Pipeline order (end-to-end)

| Step | Script | What it does | Compute |
|---|---|---|---|
| Data | `02_invitrodb_extract.py` | stream-parse invitroDB v4.3 dump → parquet | CPU ~8 min |
| Endpoints | `03_endpoint_set_design.py`, `06_endpoints_v1_expand.py` | select 156 ToxCast endpoints (n_pfas≥100 ∧ n_active≥10) | CPU |
| Baselines | `07_baseline_sweep.py`, `16_baseline_xgb_sweep.py` | Morgan-FP + RF / XGBoost, 5-fold Butina | CPU ~5 min |
| Stage-1 DA | `05_stage1_pretrain_molformer.py` | PFAS domain-adaptation pretrain (aggressive + gentle configs) | **[GPU]** ~15 min |
| Stage-2 MT | `09_stage2_multitask_finetune.py`, `10_stage2_aggregate.py` | multi-task fine-tune + aggregate folds | **[GPU]** |
| Ablation | `11_ablation_compare.py` | DA vs no-DA significance | CPU |
| Conformal | `12_…`, `19_…`, `24_…`, `28_…` | Mondrian split conformal variants | CPU |
| Few-shot | `13_few_shot_sweep.py`, `14_few_shot_aggregate.py` | N∈{10,25,50,100,all} transfer grid | **[GPU]** ~10 min |
| External Kd | `20_harvest_xie_fabregat_kd.py`, `21_…`, `29_…` | soil-water log Kd transfer | CPU/**[GPU]** |
| Factorial | `22_…`, `23_…`, `25_…`, `27_…` | matched 2×2 {frozen,ft}×{ST,MT} | **[GPU]** (23 ~4 h) |
| Generalization | `26_moleculenet_2x2.py`, `30_make_pfas_molnet_csv.py` | factorial on Tox21/SIDER/ClinTox, 2 backbones | **[GPU]** |
| OOD | `15_…`, `17_…`, `31_subfamily_out_cv.py` | leave-1-subfamily-out true OOD | **[GPU]** |
| GNN | `32_gnn_baseline.py` | from-scratch GINE MPNN multi-task | **[GPU]** |
| SI tables | `33_make_si_tables.py` | regenerate Tables S1–S6 (no training) | CPU |
| Representations | `34_morgan_saturation.py`, `35_representation_baselines.py` | fingerprint degeneracy; 8-way 1D/2D/3D sweep on matched folds | CPU (~25 min) |
| Missingness | `36_missingness_analysis.py` | structured label missingness vs Butina clusters and CV folds | CPU |
| Chem. space / AD | `37_chemspace_applicability.py` | t-SNE chemical space; applicability domain in and out of sample | CPU (~3 min) |
| Threshold metrics | `38_threshold_metrics.py` | F1 / MCC / balanced accuracy at a train-fold-selected cut | CPU (~10 min) |
| CV robustness | `39_cv_robustness.py --mode repeated` | repeat the 5-fold protocol over 5 independent partitions | **[GPU]** ~20 min |
| Overlap / encoders | `40_tox21_overlap_and_encoder_diagnostics.py` | Tox21-vs-ToxCast overlap; label-free encoder diagnostics | **[GPU]** |
| SI tables (rev.) | `41_make_si_revision_tables.py`, `42_si_endpoint_catalogue.py` | Tables S7–S13 (no training) | CPU |

## Main-text tables

| Paper element | Produced by | Headline number |
|---|---|---|
| **Table 1** (main comparison) | `07`+`16` (baselines), `09`+`10` (MT), `32` (GNN) | MT 0.764 vs XGB 0.584, won 155/156 |
| **Table 2** (DA ablation) | `11` over `05` checkpoints | DA −0.012 (NS), negative on AUROC & AUPRC |
| **Table 3** (conformal) | `12`/`19`/`24`/`28` | recycled-fold 0.93 marginal; pooled 0.923 |
| **Table 4** (external Kd) | `21` + `29` | MolFormer ρ 0.79; leave-overlap-out 0.754 |
| **Table 5** (factorial 2×2) | `22`+`23`+`25` (AUROC), `27` (AUPRC) | interaction +0.089 AUROC / +0.076 AUPRC |
| **Table 6** (dataset accounting) | derived (`03`/`06` counts) | 21,028→275→209→156→167→142 |
| **Table 7** (generalization) | `26` (full-budget, both backbones) | Tox21 +0.075(MF)/+0.041(CB); SIDER/ClinTox null |
| **Table 8** (subfamily-out OOD) | `31` | mean 0.699; UVCB 0.59, FOSA/FOSE 0.41 |

## Figures

All figure generators live in the paper repo under `figures/gen_fig*.py` and read
from `outputs/`. They emit both `.pdf` (submission) and can be rasterized to `.png`.

| Figure | Generator | Content |
|---|---|---|
| Fig 1 | `gen_fig1_overview.py` | hero scatter + few-shot curve |
| Fig 2 | `gen_fig2_architecture.py` | pipeline / architecture diagram |
| Fig 3 | `gen_fig3_ablation.py` | DA ablation bars |
| Fig 4 | `gen_fig4_conformal.py` | conformal coverage |
| Fig 5 | `gen_fig5_subfamily.py` | per-subfamily AUROC |

## Cross-validation protocol (important)

All endpoint results use **5-fold ButinaKFold** cluster-out CV (Tanimoto 0.6
cutoff), which `src/pfas_b/scaffold_split.py` auto-selects when fewer than 30
non-empty Murcko scaffolds exist — the case for linear PFAS (89% empty scaffolds).
Do not switch to random splits; it inflates AUROC by leaking near-duplicate
chemistries across folds.
