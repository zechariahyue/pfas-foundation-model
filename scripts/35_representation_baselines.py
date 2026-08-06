"""Task 35 — do other
1D / 2D / 3D molecular representations close the gap to the foundation model?

The submitted manuscript used a single classical representation (2048-bit binary
Morgan, radius 2). peer review asked whether other 1D, 2D and 3D descriptors were
evaluated; peer review pointed out that binary Morgan r=2 saturates on long-chain
PFAS (confirmed by `34_morgan_saturation.py`: 54/209 compounds are bit-for-bit
indistinguishable) and asks whether the baseline is still meaningful.

This script re-runs the classical baselines across **eight** representations on
the *identical* 5-fold Tanimoto-Butina split used by the headline multi-task
MolFormer model, so every number here is fold-matched to Table 1.

Representations
---------------
1D  composition   : 12 hand-built composition/size features (MW, nC, nF, F/C
                    ratio, longest perfluoro chain, heteroatom counts, ...)
2D  morgan_bits_r2: 2048-bit binary Morgan r=2  (the submitted baseline)
2D  morgan_bits_r3: 2048-bit binary Morgan r=3
2D  morgan_cnt_r2 : 2048-dim *count* Morgan r=2  (resolves chain length)
2D  maccs         : 167 MACCS keys
2D  rdkit2d       : all RDKit 2D descriptors (~217)
2D  rdkit2d_cnt   : rdkit2d concatenated with count Morgan r=2
3D  desc3d        : ETKDG/MMFF conformer -> RDKit 3D shape + AUTOCORR3D (~92)

Models (both on the shared split, both fold-matched to the headline)
--------------------------------------------------------------------
  * XGBoost, single-task, one model per endpoint  (the Table-1 baseline family)
  * MLP head, multi-task, 156 outputs, masked BCE (the Table-1 "Morgan-FP + MLP"
    family; identical architecture/optimiser/epoch budget to script 22)

Outputs
-------
plan_b/outputs/representation_baselines/<rep>_<model>.json
plan_b/outputs/representation_baselines.json
plan_b/outputs/REPRESENTATION_BASELINES.md
plan_b/data_cache/features_3d.npz          (conformer descriptor cache)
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
import xgboost as xgb
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.DataStructs import ConvertToNumpyArray
from sklearn.metrics import average_precision_score, roc_auc_score

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402
from pfas_b.subfamilies import classify  # noqa: E402

RDLogger.DisableLog("rdApp.*")

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUT_DIR = PROJECT / "plan_b/outputs/representation_baselines"
CACHE_3D = PROJECT / "plan_b/data_cache/features_3d.npz"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_FOLDS = 5
EPOCHS = 200            # identical to script 22
LR = 1.0e-3
WEIGHT_DECAY = 0.01
HEAD_HIDDEN = 512
HEAD_DROPOUT = 0.1
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
# Each fit sees ~170 x <2k floats; oversubscribing threads costs ~5x wall clock
# (measured: 5.0 s/fit at n_jobs=-1 vs 1.1 s/fit at n_jobs=4 on this box).
XGB_THREADS = 4


# ==========================================================================
# Featurisers
# ==========================================================================
def f_morgan_bits(mol, radius, nbits=2048):
    arr = np.zeros((nbits,), dtype=np.float64)
    ConvertToNumpyArray(
        AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=nbits), arr)
    return arr


def f_morgan_counts(mol, radius, nbits=2048):
    fp = AllChem.GetHashedMorganFingerprint(mol, radius=radius, nBits=nbits)
    arr = np.zeros((nbits,), dtype=np.float64)
    for idx, cnt in fp.GetNonzeroElements().items():
        arr[idx] = float(cnt)
    return arr


def f_maccs(mol):
    arr = np.zeros((167,), dtype=np.float64)
    ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), arr)
    return arr


_DESC = list(Descriptors.descList)


def f_rdkit2d(mol):
    out = []
    for _, fn in _DESC:
        try:
            v = fn(mol)
        except Exception:
            v = 0.0
        out.append(0.0 if v is None or not np.isfinite(v) else float(v))
    return np.asarray(out, dtype=np.float64)


def f_composition(mol, smi):
    """A deliberately minimal 1D representation: bulk composition + chain size.

    This is the cheapest descriptor set that *does* encode perfluoroalkyl chain
    length, which binary Morgan r=2 does not. It is included to separate
    "the baseline lacks chain length" from "the baseline lacks a pretrained
    representation".
    """
    c = classify(smi)
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    nC = atoms.count("C")
    nF = atoms.count("F")
    return np.asarray([
        Descriptors.MolWt(mol),
        float(nC), float(nF),
        nF / max(nC, 1),
        float(c.chain_length),
        float(atoms.count("O")), float(atoms.count("S")),
        float(atoms.count("N")), float(atoms.count("Cl") + atoms.count("Br")),
        float(mol.GetNumHeavyAtoms()),
        float(Descriptors.NumRotatableBonds(mol)),
        float(Descriptors.RingCount(mol)),
    ], dtype=np.float64)


_3D_SCALARS = [
    ("Asphericity", rdMolDescriptors.CalcAsphericity),
    ("Eccentricity", rdMolDescriptors.CalcEccentricity),
    ("InertialShapeFactor", rdMolDescriptors.CalcInertialShapeFactor),
    ("NPR1", rdMolDescriptors.CalcNPR1),
    ("NPR2", rdMolDescriptors.CalcNPR2),
    ("PMI1", rdMolDescriptors.CalcPMI1),
    ("PMI2", rdMolDescriptors.CalcPMI2),
    ("PMI3", rdMolDescriptors.CalcPMI3),
    ("RadiusOfGyration", rdMolDescriptors.CalcRadiusOfGyration),
    ("SpherocityIndex", rdMolDescriptors.CalcSpherocityIndex),
    ("PBF", rdMolDescriptors.CalcPBF),
]


def f_desc3d(smi: str) -> np.ndarray:
    """ETKDG conformer -> MMFF optimise -> RDKit 3D shape + AUTOCORR3D."""
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return np.zeros(11 + 80, dtype=np.float64)
    mol = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = SEED
    ps.useRandomCoords = True
    if AllChem.EmbedMolecule(mol, ps) != 0:
        ps.maxIterations = 2000
        if AllChem.EmbedMolecule(mol, ps) != 0:
            return np.zeros(11 + 80, dtype=np.float64)
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=1000)
    except Exception:
        pass
    vals = []
    for _, fn in _3D_SCALARS:
        try:
            v = fn(mol)
        except Exception:
            v = 0.0
        vals.append(0.0 if v is None or not np.isfinite(v) else float(v))
    try:
        ac = rdMolDescriptors.CalcAUTOCORR3D(mol)
        ac = [0.0 if (v is None or not np.isfinite(v)) else float(v) for v in ac]
    except Exception:
        ac = [0.0] * 80
    return np.asarray(vals + list(ac)[:80], dtype=np.float64)


def build_features(smiles: list[str]) -> dict[str, np.ndarray]:
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    feats: dict[str, np.ndarray] = {}
    feats["composition_1d"] = np.vstack([f_composition(m, s)
                                         for m, s in zip(mols, smiles)])
    feats["morgan_bits_r2"] = np.vstack([f_morgan_bits(m, 2) for m in mols])
    feats["morgan_bits_r3"] = np.vstack([f_morgan_bits(m, 3) for m in mols])
    feats["morgan_cnt_r2"] = np.vstack([f_morgan_counts(m, 2) for m in mols])
    feats["maccs"] = np.vstack([f_maccs(m) for m in mols])
    feats["rdkit2d"] = np.vstack([f_rdkit2d(m) for m in mols])
    feats["rdkit2d_cnt"] = np.hstack([feats["rdkit2d"], feats["morgan_cnt_r2"]])

    if CACHE_3D.exists():
        d3 = np.load(CACHE_3D, allow_pickle=True)
        if list(d3["smiles"]) == list(smiles):
            feats["desc3d"] = d3["X"]
            print("  3D descriptors: loaded from cache", flush=True)
    if "desc3d" not in feats:
        t0 = time.time()
        X3 = np.vstack([f_desc3d(s) for s in smiles])
        np.savez_compressed(CACHE_3D, X=X3, smiles=np.array(smiles, dtype=object))
        n_fail = int((np.abs(X3).sum(axis=1) == 0).sum())
        print(f"  3D descriptors: embedded {len(smiles)} mols in "
              f"{time.time()-t0:.0f}s ({n_fail} conformer failures)", flush=True)
        feats["desc3d"] = X3

    # Drop all-constant columns per representation (they carry no signal and
    # break standardisation).
    for k, V in feats.items():
        keep = V.std(axis=0) > 1e-9
        if keep.sum() == 0:
            keep[:] = True
        feats[k] = np.ascontiguousarray(V[:, keep])
    return feats


# ==========================================================================
# Models
# ==========================================================================
class MLPHead(nn.Module):
    def __init__(self, in_dim: int, n_out: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(in_dim, HEAD_HIDDEN),
            nn.GELU(),
            nn.Dropout(HEAD_DROPOUT),
            nn.Linear(HEAD_HIDDEN, n_out),
        )

    def forward(self, x):
        return self.net(x)


def masked_bce(logits, labels, mask):
    raw = F.binary_cross_entropy_with_logits(logits, labels, reduction="none")
    return (raw * mask).sum() / mask.sum().clamp_min(1.0)


def standardize(train_x, *others):
    mu = train_x.mean(axis=0, keepdims=True)
    sd = train_x.std(axis=0, keepdims=True)
    sd = np.where(sd < 1e-6, 1.0, sd)
    return tuple(np.clip((a - mu) / sd, -20.0, 20.0) for a in (train_x, *others))


def fold_macro(y_true, y_score, mask):
    aurocs, auprcs = [], []
    for k in range(y_true.shape[1]):
        mk = mask[:, k] > 0
        if mk.sum() < 5:
            aurocs.append(np.nan); auprcs.append(np.nan); continue
        yt, ys = y_true[mk, k], y_score[mk, k]
        if len(np.unique(yt)) < 2 or not np.all(np.isfinite(ys)):
            aurocs.append(np.nan); auprcs.append(np.nan); continue
        aurocs.append(roc_auc_score(yt, ys))
        auprcs.append(average_precision_score(yt, ys))
    return np.array(aurocs, float), np.array(auprcs, float)


def run_mlp_multitask(feats, splits, Y, mask):
    K = Y.shape[1]
    fa, fp_, per_ep = [], [], []
    for f, (tr, va) in enumerate(splits):
        Xtr, Xva = standardize(feats[tr], feats[va])
        torch.manual_seed(SEED)
        model = MLPHead(Xtr.shape[1], K).to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        xtr = torch.tensor(Xtr, dtype=torch.float32, device=DEVICE)
        ytr = torch.tensor(np.where(mask[tr] > 0, Y[tr], 0.0),
                           dtype=torch.float32, device=DEVICE)
        mtr = torch.tensor(mask[tr], dtype=torch.float32, device=DEVICE)
        model.train()
        for _ in range(EPOCHS):
            opt.zero_grad()
            masked_bce(model(xtr), ytr, mtr).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            scores = model(torch.tensor(Xva, dtype=torch.float32,
                                        device=DEVICE)).float().cpu().numpy()
        au, ap = fold_macro(Y[va], scores, mask[va])
        per_ep.append(au); fa.append(np.nanmean(au)); fp_.append(np.nanmean(ap))
        print(f"    fold {f}: AUROC {np.nanmean(au):.4f}  AUPRC {np.nanmean(ap):.4f}",
              flush=True)
    return fa, fp_, per_ep


def run_xgb_singletask(feats, splits, Y, mask):
    K = Y.shape[1]
    fa, fp_, per_ep = [], [], []
    for f, (tr, va) in enumerate(splits):
        scores = np.full((len(va), K), np.nan, dtype=np.float64)
        for k in range(K):
            trk = tr[mask[tr, k] > 0]
            vak = mask[va, k] > 0
            if len(trk) < 5 or len(np.unique(Y[trk, k])) < 2 or vak.sum() == 0:
                continue
            ytk = Y[trk, k]
            pos, neg = float((ytk == 1).sum()), float((ytk == 0).sum())
            clf = xgb.XGBClassifier(
                n_estimators=500, max_depth=6, learning_rate=0.05, n_jobs=XGB_THREADS,
                random_state=SEED + f, eval_metric="logloss",
                scale_pos_weight=max(neg / max(pos, 1.0), 1.0),
                tree_method="hist", verbosity=0)
            clf.fit(feats[trk], ytk)
            scores[vak, k] = clf.predict_proba(feats[va][vak])[:, 1]
        au, ap = fold_macro(Y[va], scores, mask[va])
        per_ep.append(au); fa.append(np.nanmean(au)); fp_.append(np.nanmean(ap))
        print(f"    fold {f}: AUROC {np.nanmean(au):.4f}  AUPRC {np.nanmean(ap):.4f}",
              flush=True)
    return fa, fp_, per_ep


def summarise(name, model, fa, fp_, per_ep):
    fa, fp_ = np.array(fa), np.array(fp_)
    return {
        "representation": name, "model": model,
        "macro_auroc_mean": float(fa.mean()), "macro_auroc_std": float(fa.std()),
        "macro_auprc_mean": float(fp_.mean()), "macro_auprc_std": float(fp_.std()),
        "per_fold_auroc": fa.tolist(), "per_fold_auprc": fp_.tolist(),
        "per_endpoint_auroc_by_fold": [a.tolist() for a in per_ep],
    }


def main(only_reps: list[str] | None = None, summarise_only: bool = False):
    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT,
                                             endpoint_filter="aeid_")
    smiles = df["smiles"].astype(str).tolist()
    Yraw = df[endpoint_ids].to_numpy(dtype=float)
    mask = (Yraw >= 0).astype(np.float32)
    Y = np.where(mask > 0, Yraw, 0.0)
    splits = list(ScaffoldKFold(n_folds=N_FOLDS, seed=SEED).split(smiles))
    print(f"{len(smiles)} PFAS x {len(endpoint_ids)} endpoints; "
          f"fold sizes {[len(v) for _, v in splits]}", flush=True)

    print("building features ...", flush=True)
    feats = build_features(smiles)
    for k, V in feats.items():
        print(f"  {k:<16s} -> {V.shape}", flush=True)

    results = []
    for rep, V in feats.items():
        for model, runner in (("xgb_singletask", run_xgb_singletask),
                              ("mlp_multitask", run_mlp_multitask)):
            out_json = OUT_DIR / f"{rep}__{model}.json"
            if out_json.exists():
                results.append(json.loads(out_json.read_text(encoding="utf-8")))
                print(f"[{rep} / {model}] cached", flush=True)
                continue
            if summarise_only or (only_reps and rep not in only_reps):
                continue
            print(f"[{rep} / {model}] running ...", flush=True)
            t0 = time.time()
            fa, fp_, per_ep = runner(V, splits, Y, mask)
            rec = summarise(rep, model, fa, fp_, per_ep)
            rec["seconds"] = round(time.time() - t0, 1)
            rec["dim"] = int(V.shape[1])
            out_json.write_text(json.dumps(rec, indent=2), encoding="utf-8")
            results.append(rec)
            print(f"[{rep} / {model}] macro AUROC "
                  f"{rec['macro_auroc_mean']:.4f} +/- {rec['macro_auroc_std']:.4f} "
                  f"({rec['seconds']:.0f}s)", flush=True)

    (PROJECT / "plan_b/outputs/representation_baselines.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")

    # ---- markdown summary --------------------------------------------------
    order = ["composition_1d", "morgan_bits_r2", "morgan_bits_r3", "morgan_cnt_r2",
             "maccs", "rdkit2d", "rdkit2d_cnt", "desc3d"]
    pretty = {
        "composition_1d": "1D composition (12)",
        "morgan_bits_r2": "2D Morgan bits r=2 (submitted baseline)",
        "morgan_bits_r3": "2D Morgan bits r=3",
        "morgan_cnt_r2": "2D Morgan counts r=2",
        "maccs": "2D MACCS keys",
        "rdkit2d": "2D RDKit descriptors",
        "rdkit2d_cnt": "2D RDKit descriptors + Morgan counts",
        "desc3d": "3D conformer shape + AUTOCORR3D",
    }
    by = {(r["representation"], r["model"]): r for r in results}
    md = ["# Alternative molecular representations under the headline split",
          "",
          "All rows use the *same* 5-fold Tanimoto-Butina split as the headline "
          "MolFormer model, so they are fold-matched to Table 1.",
          "",
          "| Representation | dim | XGBoost single-task | MLP multi-task |",
          "|---|---:|---:|---:|"]
    for rep in order:
        x = by.get((rep, "xgb_singletask")); m = by.get((rep, "mlp_multitask"))
        if not x:
            continue
        md.append(
            f"| {pretty[rep]} | {x['dim']} | "
            f"{x['macro_auroc_mean']:.3f} ± {x['macro_auroc_std']:.3f} | "
            f"{m['macro_auroc_mean']:.3f} ± {m['macro_auroc_std']:.3f} |"
            if m else
            f"| {pretty[rep]} | {x['dim']} | "
            f"{x['macro_auroc_mean']:.3f} ± {x['macro_auroc_std']:.3f} | — |")
    md += ["",
           "Reference: fine-tuned MolFormer-XL + multi-task heads = "
           "**0.764 ± 0.100** on the same folds.",
           "",
           "Generated by `plan_b/scripts/35_representation_baselines.py`."]
    (PROJECT / "plan_b/outputs/REPRESENTATION_BASELINES.md").write_text(
        "\n".join(md), encoding="utf-8")
    print("\nwrote REPRESENTATION_BASELINES.md", flush=True)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", nargs="*", default=None,
                    help="only run these representations (default: all)")
    ap.add_argument("--summarise-only", action="store_true",
                    help="skip all fitting; rebuild the summary from cached JSONs")
    a = ap.parse_args()
    main(only_reps=a.reps, summarise_only=a.summarise_only)
