"""B1 baseline — Morgan fingerprints + Random Forest / XGBoost.

Designed to consume any `labels.csv` with the canonical schema:
    dtxsid, smiles, label, label_kind ("regression" or "binary")

Returns per-fold metrics and a single aggregated row for the leaderboard.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from scipy.stats import spearmanr
import xgboost as xgb

from .scaffold_split import ScaffoldKFold

RDLogger.DisableLog("rdApp.*")


def morgan_fp(smiles: str, n_bits: int = 2048, radius: int = 2) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros(n_bits, dtype=np.int8)
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=n_bits)
    arr = np.zeros((n_bits,), dtype=np.int8)
    from rdkit.DataStructs import ConvertToNumpyArray

    ConvertToNumpyArray(fp, arr)
    return arr


@dataclass
class BaselineResult:
    endpoint_id: str
    label_kind: Literal["binary", "regression"]
    n_total: int
    n_folds: int
    per_fold: list[dict] = field(default_factory=list)
    aggregate: dict = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {
                "endpoint_id": self.endpoint_id,
                "label_kind": self.label_kind,
                "n_total": self.n_total,
                "n_folds": self.n_folds,
                "per_fold": self.per_fold,
                "aggregate": self.aggregate,
            },
            indent=2,
            default=float,
        )


def _binary_metrics(y_true: np.ndarray, y_score: np.ndarray) -> dict:
    out = {}
    if len(np.unique(y_true)) >= 2:
        out["auroc"] = roc_auc_score(y_true, y_score)
        out["auprc"] = average_precision_score(y_true, y_score)
    else:
        out["auroc"] = float("nan")
        out["auprc"] = float("nan")
    return out


def _regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    rho, _ = spearmanr(y_true, y_pred)
    return {
        "spearman": float(rho) if rho == rho else float("nan"),
        "r2": r2_score(y_true, y_pred),
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
    }


def run_morgan_rf(
    df: pd.DataFrame,
    endpoint_id: str,
    n_folds: int = 5,
    seed: int = 42,
    n_estimators: int = 500,
    n_jobs: int = -1,
    model_kind: str = "rf",
) -> BaselineResult:
    """Run Morgan-FP + {RF | XGBoost} under scaffold-out k-fold CV.

    Expects df columns: dtxsid, smiles, label, label_kind.

    model_kind:
      "rf"  — scikit-learn RandomForest (default; original B1 baseline)
      "xgb" — XGBoost (B1b, stronger single-task baseline per W1)
    """
    if "label_kind" not in df.columns:
        raise ValueError("df must have a 'label_kind' column ('binary' or 'regression').")
    label_kind = df["label_kind"].iloc[0]
    assert label_kind in ("binary", "regression"), label_kind

    smiles = df["smiles"].astype(str).tolist()
    y = df["label"].to_numpy()

    print(f"[{endpoint_id}] computing Morgan FPs for {len(smiles):,} mols ...",
          flush=True)
    X = np.vstack([morgan_fp(s) for s in smiles])

    fold_records: list[dict] = []
    splitter = ScaffoldKFold(n_folds=n_folds, seed=seed)

    for k, (tr, va) in enumerate(splitter.split(smiles)):
        if label_kind == "binary":
            if model_kind == "xgb":
                # Class-balance weight for XGBoost
                pos = float((y[tr] == 1).sum())
                neg = float((y[tr] == 0).sum())
                spw = max(neg / max(pos, 1.0), 1.0)
                model = xgb.XGBClassifier(
                    n_estimators=n_estimators,
                    max_depth=6,
                    learning_rate=0.05,
                    n_jobs=n_jobs,
                    random_state=seed + k,
                    eval_metric="logloss",
                    scale_pos_weight=spw,
                    tree_method="hist",
                    verbosity=0,
                )
            else:
                model = RandomForestClassifier(
                    n_estimators=n_estimators,
                    n_jobs=n_jobs,
                    random_state=seed + k,
                    class_weight="balanced",
                )
            model.fit(X[tr], y[tr])
            try:
                score = model.predict_proba(X[va])[:, 1]
            except IndexError:
                # XGBoost / sklearn can return shape (N, 1) on single-class train.
                # Coerce to a score that always wins for the only-class present.
                proba = model.predict_proba(X[va])
                score = proba[:, 0]
            metrics = _binary_metrics(y[va], score)
        else:
            if model_kind == "xgb":
                model = xgb.XGBRegressor(
                    n_estimators=n_estimators,
                    max_depth=6,
                    learning_rate=0.05,
                    n_jobs=n_jobs,
                    random_state=seed + k,
                    tree_method="hist",
                    verbosity=0,
                )
            else:
                model = RandomForestRegressor(
                    n_estimators=n_estimators,
                    n_jobs=n_jobs,
                    random_state=seed + k,
                )
            model.fit(X[tr], y[tr])
            score = model.predict(X[va])
            metrics = _regression_metrics(y[va], score)
        fold_records.append({"fold": k, "n_train": int(len(tr)),
                             "n_val": int(len(va)), **metrics})
        print(f"  fold {k}: " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()),
              flush=True)

    # Aggregate (mean ± std across folds)
    agg = {}
    metric_keys = [k for k in fold_records[0] if k not in ("fold", "n_train", "n_val")]
    for mk in metric_keys:
        vals = np.array([r[mk] for r in fold_records], dtype=float)
        agg[f"{mk}_mean"] = float(np.nanmean(vals))
        agg[f"{mk}_std"] = float(np.nanstd(vals))

    return BaselineResult(
        endpoint_id=endpoint_id,
        label_kind=label_kind,
        n_total=len(df),
        n_folds=n_folds,
        per_fold=fold_records,
        aggregate=agg,
    )


def run_endpoint(labels_csv: Path, endpoint_id: str | None = None,
                 out_dir: Path | None = None,
                 model_kind: str = "rf") -> BaselineResult:
    """Convenience wrapper: load labels.csv, run baseline, persist JSON."""
    df = pd.read_csv(labels_csv)
    df.columns = [c.lower() for c in df.columns]
    if endpoint_id is None:
        if labels_csv.name == "labels.csv":
            endpoint_id = labels_csv.parent.name
        else:
            endpoint_id = labels_csv.stem
    result = run_morgan_rf(df, endpoint_id=endpoint_id, model_kind=model_kind)
    if out_dir is None:
        default = "baseline_morgan_rf" if model_kind == "rf" else f"baseline_morgan_{model_kind}"
        out_dir = Path(r"d:/PFas/plan_b/outputs") / default
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{endpoint_id}.json").write_text(result.to_json(), encoding="utf-8")
    return result
