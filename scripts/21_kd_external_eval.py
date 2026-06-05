"""External validity test — predict log Kd on the Fabregat-Palau dataset.

Three models compared on the same 5-fold ButinaKFold splits of the 21
matched PFAS:

  M1: Morgan FP + Random Forest regressor      (single-task baseline)
  M2: Morgan FP + XGBoost regressor            (stronger single-task)
  M3: MolFormer frozen-encoder + linear head   (transferred representation)

For M3 we use the off-the-shelf MolFormer (since Stage-1 DA gave nothing).
We extract `[CLS]` embeddings once, then fit a Ridge regression head.

Metrics: Spearman ρ, R², MAE, RMSE — all on held-out folds.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.DataStructs import ConvertToNumpyArray
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
)
from scipy.stats import spearmanr
from transformers import AutoModel, AutoTokenizer
import xgboost as xgb

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402

RDLogger.DisableLog("rdApp.*")

KD_CSV = PROJECT / "datasets/pfas/published_endpoints/kd_soil_water_xie2024/labels_per_pfas.csv"
OUT_MD = PROJECT / "plan_b/outputs/external_kd_validation.md"


def morgan(smi: str, n_bits=2048, r=2):
    m = Chem.MolFromSmiles(smi)
    fp = AllChem.GetMorganFingerprintAsBitVect(m, radius=r, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)
    ConvertToNumpyArray(fp, arr)
    return arr


def molformer_embeddings(smiles_list: list[str]) -> np.ndarray:
    print("loading MolFormer (off-the-shelf) for embedding extraction ...",
          flush=True)
    tok = AutoTokenizer.from_pretrained(
        "ibm/MoLFormer-XL-both-10pct", trust_remote_code=True
    )
    model = AutoModel.from_pretrained(
        "ibm/MoLFormer-XL-both-10pct", trust_remote_code=True
    ).eval()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    embs = []
    with torch.no_grad():
        for smi in smiles_list:
            enc = tok(str(smi), return_tensors="pt", padding="max_length",
                       max_length=202, truncation=True).to(dev)
            out = model(**enc, output_hidden_states=False)
            last = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
            cls_emb = last[:, 0, :].squeeze(0).float().cpu().numpy()
            embs.append(cls_emb)
    return np.stack(embs)


def metrics(y_true, y_pred):
    rho, _ = spearmanr(y_true, y_pred)
    return {
        "spearman": float(rho) if rho == rho else float("nan"),
        "r2": float(r2_score(y_true, y_pred)),
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def cross_val(X, y, model_factory, smiles, n_folds=5, seed=42):
    splitter = ScaffoldKFold(n_folds=n_folds, seed=seed)
    fold_records = []
    for k, (tr, va) in enumerate(splitter.split(smiles)):
        m = model_factory(seed + k)
        m.fit(X[tr], y[tr])
        pred = m.predict(X[va])
        fold_records.append({"fold": k, "n_tr": len(tr), "n_va": len(va),
                              **metrics(y[va], pred)})
    return fold_records


def aggregate(rows):
    metric_keys = [k for k in rows[0] if k not in ("fold", "n_tr", "n_va")]
    return {f"{k}_mean": float(np.nanmean([r[k] for r in rows]))
            for k in metric_keys} | {
            f"{k}_std": float(np.nanstd([r[k] for r in rows]))
            for k in metric_keys
        }


def main():
    df = pd.read_csv(KD_CSV)
    print(f"loaded {len(df)} unique PFAS with log Kd labels", flush=True)
    print(f"label range: [{df['label'].min():.2f}, {df['label'].max():.2f}], "
          f"mean: {df['label'].mean():.2f}", flush=True)

    smiles = df["smiles"].astype(str).tolist()
    y = df["label"].to_numpy(dtype=float)

    # Compute features
    print("\ncomputing Morgan FPs ...", flush=True)
    X_morgan = np.vstack([morgan(s) for s in smiles])

    print("computing MolFormer [CLS] embeddings ...", flush=True)
    X_mf = molformer_embeddings(smiles)
    print(f"  Morgan FP shape: {X_morgan.shape}", flush=True)
    print(f"  MolFormer emb shape: {X_mf.shape}", flush=True)

    # CV with all 3 models
    print("\n--- M1: Morgan FP + RandomForest ---", flush=True)
    m1 = cross_val(X_morgan, y, lambda s: RandomForestRegressor(
        n_estimators=300, random_state=s, n_jobs=-1), smiles)

    print("\n--- M2: Morgan FP + XGBoost ---", flush=True)
    m2 = cross_val(X_morgan, y, lambda s: xgb.XGBRegressor(
        n_estimators=300, max_depth=4, learning_rate=0.05,
        random_state=s, n_jobs=-1, tree_method="hist", verbosity=0), smiles)

    print("\n--- M3: MolFormer (off-the-shelf) [CLS] + RidgeCV ---", flush=True)
    m3 = cross_val(X_mf, y, lambda s: RidgeCV(
        alphas=[0.01, 0.1, 1.0, 10.0, 100.0]), smiles)

    print("\n=== Summary ===")
    for label, rows in [("M1 Morgan+RF", m1), ("M2 Morgan+XGB", m2),
                         ("M3 MolFormer+Ridge", m3)]:
        agg = aggregate(rows)
        print(f"  {label:<22}  spearman={agg['spearman_mean']:+.3f}+/-{agg['spearman_std']:.3f}   "
              f"r2={agg['r2_mean']:+.3f}+/-{agg['r2_std']:.3f}   "
              f"mae={agg['mae_mean']:.3f}+/-{agg['mae_std']:.3f}")

    # Write markdown
    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# External validity — log Kd regression on Fabregat-Palau 2025\n\n")
        f.write("Dataset: 21 unique PFAS with mean log Kd across 955 (PFAS, soil) "
                "measurements from the Fabregat-Palau 2025 ES&T SI dataset "
                "(figshare doi 10.1021/acs.est.4c13284.s002).\n\n")
        f.write("**Critical context**: the 21 PFAS overlap with Plan B's 209 "
                "ToxCast PFAS as follows — 16 are in-distribution (same mol, "
                "new endpoint), 5 are truly held-out (TFA, 10:2 FTOH, 4:2 FTOH, "
                "PFDoA, ADONA).\n\n")
        f.write("5-fold ButinaKFold cluster-out CV (Tanimoto 0.6 cutoff).\n\n")
        f.write("| Model | Features | Spearman ρ | R² | MAE (log Kd) | RMSE |\n")
        f.write("|---|---|---:|---:|---:|---:|\n")
        for label, rows, feat in [
            ("M1 Morgan+RF", m1, "2048-bit Morgan r=2"),
            ("M2 Morgan+XGB", m2, "2048-bit Morgan r=2"),
            ("M3 MolFormer + Ridge", m3, "MolFormer-XL [CLS] (768-d)"),
        ]:
            agg = aggregate(rows)
            f.write(f"| {label} | {feat} | "
                    f"{agg['spearman_mean']:+.3f} ± {agg['spearman_std']:.3f} | "
                    f"{agg['r2_mean']:+.3f} ± {agg['r2_std']:.3f} | "
                    f"{agg['mae_mean']:.3f} ± {agg['mae_std']:.3f} | "
                    f"{agg['rmse_mean']:.3f} ± {agg['rmse_std']:.3f} |\n")
        f.write("\n## Per-fold breakdown\n\n")
        for label, rows in [("M1 Morgan+RF", m1), ("M2 Morgan+XGB", m2),
                              ("M3 MolFormer + Ridge", m3)]:
            f.write(f"\n### {label}\n\n")
            f.write(pd.DataFrame(rows).round(3).to_markdown(index=False))
            f.write("\n")
    print(f"\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
