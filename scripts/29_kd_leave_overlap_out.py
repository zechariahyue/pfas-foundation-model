"""Task 29 — leave-overlap-out Kd transfer (truly unseen chemistry).

The headline Kd test (script 21) uses ButinaKFold over the 42 matched PFAS, so
a held-out fold can still sit one CF2 away from a training PFAS, and 23 of the
42 PFAS also appear in Plan B's 209 ToxCast set. This script runs the strict
version of the transfer claim:

  train  = the 23 Kd PFAS that overlap the 209 ToxCast PFAS (in-distribution)
  test   = the 19 Kd PFAS whose chemistry (DTXSID and SMILES) never appears in
           the ToxCast universe at all (truly unseen)

If the off-the-shelf MolFormer [CLS] + Ridge head still tracks log Kd on these
19 structurally novel PFAS — and still beats the Morgan-FP baselines — the
representation transfer is not an artifact of near-duplicate leakage. A
bootstrap 95% CI over the 19 test points is reported because the held-out set
is small.

Run:  python d:/PFas/plan_b/scripts/29_kd_leave_overlap_out.py
Output: outputs/external_kd_leave_overlap_out.md + .json
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import RidgeCV
import xgboost as xgb

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402

# Reuse the exact feature/metric helpers from script 21 (module name starts
# with a digit, so load it by path).
_spec = importlib.util.spec_from_file_location(
    "kd21", PROJECT / "plan_b/scripts/21_kd_external_eval.py")
kd21 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kd21)

KD_CSV = PROJECT / "datasets/pfas/published_endpoints/kd_soil_water_xie2024/labels_per_pfas.csv"
OUT_MD = PROJECT / "plan_b/outputs/external_kd_leave_overlap_out.md"
OUT_JSON = PROJECT / "plan_b/outputs/external_kd_leave_overlap_out.json"


def boot_spearman_ci(y_true, y_pred, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(y_true)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        r, _ = spearmanr(y_true[idx], y_pred[idx])
        if r == r:
            vals.append(r)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    # --- identify ToxCast training chemistry (the 209 PFAS) ---
    tox_df, _ = load_multitask_labels(
        PROJECT / "plan_b/data_cache/toxcast_pfas",
        PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv",
        endpoint_filter="aeid_")
    tox_dtx = set(tox_df["dtxsid"].astype(str))
    tox_smi = set(tox_df["smiles"].astype(str))

    kd = pd.read_csv(KD_CSV)
    overlap = (kd["dtxsid"].astype(str).isin(tox_dtx)
               | kd["smiles"].astype(str).isin(tox_smi)).to_numpy()
    smiles = kd["smiles"].astype(str).tolist()
    y = kd["label"].to_numpy(dtype=float)

    tr = np.where(overlap)[0]
    te = np.where(~overlap)[0]
    print(f"train (in-distribution overlap): {len(tr)} PFAS", flush=True)
    print(f"test  (truly unseen chemistry):  {len(te)} PFAS", flush=True)

    # --- features ---
    X_morgan = np.vstack([kd21.morgan(s) for s in smiles])
    X_mf = kd21.molformer_embeddings(smiles)

    models = {
        "M1 Morgan+RF": (X_morgan,
                         lambda: RandomForestRegressor(n_estimators=300,
                                                       random_state=42, n_jobs=-1)),
        "M2 Morgan+XGB": (X_morgan,
                          lambda: xgb.XGBRegressor(n_estimators=300, max_depth=4,
                                                   learning_rate=0.05, random_state=42,
                                                   n_jobs=-1, tree_method="hist",
                                                   verbosity=0)),
        "M3 MolFormer[CLS]+RidgeCV": (X_mf,
                                      lambda: RidgeCV(alphas=[0.01, 0.1, 1.0, 10.0, 100.0])),
    }

    results = {}
    for name, (X, factory) in models.items():
        m = factory()
        m.fit(X[tr], y[tr])
        pred = m.predict(X[te])
        met = kd21.metrics(y[te], pred)
        lo, hi = boot_spearman_ci(y[te], pred)
        met["spearman_ci95"] = [lo, hi]
        results[name] = met
        print(f"  {name:<26} spearman={met['spearman']:+.3f} "
              f"[{lo:+.3f},{hi:+.3f}]  R2={met['r2']:+.3f}  "
              f"MAE={met['mae']:.3f}", flush=True)

    summary = {
        "n_train_overlap": int(len(tr)),
        "n_test_unseen": int(len(te)),
        "test_pfas": kd.loc[~overlap, "pfas_name"].tolist(),
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# Leave-overlap-out Kd — transfer to truly unseen PFAS chemistry\n\n")
        f.write(f"Train on the **{len(tr)}** Kd PFAS that also appear in Plan B's "
                f"209 ToxCast set (in-distribution); test on the **{len(te)}** "
                f"Kd PFAS whose DTXSID and SMILES never appear anywhere in the "
                f"ToxCast universe (truly unseen chemistry). Single fixed split "
                f"(not CV); Spearman 95% CI by bootstrap over the "
                f"{len(te)} test points.\n\n")
        f.write("| Model | Spearman ρ (test) | 95% CI | R² | MAE (log Kd) | RMSE |\n")
        f.write("|---|---:|---:|---:|---:|---:|\n")
        for name, met in results.items():
            lo, hi = met["spearman_ci95"]
            f.write(f"| {name} | {met['spearman']:+.3f} | "
                    f"[{lo:+.3f}, {hi:+.3f}] | {met['r2']:+.3f} | "
                    f"{met['mae']:.3f} | {met['rmse']:.3f} |\n")
        f.write(f"\nHeld-out (unseen) PFAS ({len(te)}): "
                + ", ".join(summary["test_pfas"]) + ".\n\n")
        f.write("Interpretation: if MolFormer[CLS]+Ridge retains a positive "
                "Spearman and beats the Morgan baselines on these structurally "
                "novel PFAS, the representation transfer is not driven by "
                "near-duplicate leakage between train and test. The small "
                "held-out N is reflected in the bootstrap CI and should be read "
                "as a directional check, not a precise effect size.\n")
    print(f"\nwrote {OUT_MD}\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
