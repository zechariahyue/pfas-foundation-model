"""Task 34 — does 2048-bit Morgan (radius 2) saturate on long-chain PFAS?

Binary Morgan fingerprints at radius 2 cannot separate long-chain perfluoroalkyl
carboxylic acids (PFCAs): members of the homologous series above roughly seven
perfluorinated carbons hash to the same bits, so their Tanimoto similarity is
exactly 1. This script asks how far that degeneracy extends and whether the
fingerprint baseline is still a meaningful comparator for this chemistry.

This script tests that claim directly on the 209 evaluation PFAS and quantifies
how far the saturation extends across fingerprint variants:

  * exact-duplicate ("collision") groups under each representation
  * the PFCA homologous series specifically (C4..C18 perfluoroalkyl acids)
  * how many of the 156 endpoints contain at least one colliding pair with
    *disagreeing* labels -- i.e. label pairs the baseline provably cannot get
    right (an information-theoretic ceiling on the fingerprint baseline)

No model training. Pure RDKit + numpy, ~30 s.

Outputs
-------
plan_b/outputs/morgan_saturation.json
plan_b/outputs/MORGAN_SATURATION.md
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, MACCSkeys, rdMolDescriptors
from rdkit.DataStructs import BulkTanimotoSimilarity

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.subfamilies import classify  # noqa: E402

RDLogger.DisableLog("rdApp.*")

OUTPUTS = PROJECT / "plan_b/outputs"
LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"


# --------------------------------------------------------------------------
# Featurisers under test
# --------------------------------------------------------------------------
def _mol(smi: str):
    return Chem.MolFromSmiles(smi)


def fp_morgan_bits(mol, radius=2, nbits=2048):
    return AllChem.GetMorganFingerprintAsBitVect(mol, radius=radius, nBits=nbits)


def vec_morgan_bits(mol, radius=2, nbits=2048):
    from rdkit.DataStructs import ConvertToNumpyArray
    arr = np.zeros((nbits,), dtype=np.float64)
    ConvertToNumpyArray(fp_morgan_bits(mol, radius, nbits), arr)
    return arr


def vec_morgan_counts(mol, radius=2, nbits=2048):
    fp = AllChem.GetHashedMorganFingerprint(mol, radius=radius, nBits=nbits)
    arr = np.zeros((nbits,), dtype=np.float64)
    for idx, cnt in fp.GetNonzeroElements().items():
        arr[idx] = cnt
    return arr


def vec_maccs(mol):
    from rdkit.DataStructs import ConvertToNumpyArray
    arr = np.zeros((167,), dtype=np.float64)
    ConvertToNumpyArray(MACCSkeys.GenMACCSKeys(mol), arr)
    return arr


_DESC_LIST = [(n, f) for n, f in Descriptors.descList]


def vec_rdkit2d(mol):
    out = []
    for _, f in _DESC_LIST:
        try:
            v = f(mol)
        except Exception:
            v = 0.0
        out.append(0.0 if v is None or not np.isfinite(v) else float(v))
    return np.asarray(out, dtype=np.float64)


REPRESENTATIONS = {
    "Morgan bits r=2 (2048)": lambda m: vec_morgan_bits(m, 2, 2048),
    "Morgan bits r=3 (2048)": lambda m: vec_morgan_bits(m, 3, 2048),
    "Morgan counts r=2 (2048)": lambda m: vec_morgan_counts(m, 2, 2048),
    "Morgan counts r=3 (2048)": lambda m: vec_morgan_counts(m, 3, 2048),
    "MACCS (167)": vec_maccs,
    "RDKit 2D descriptors": vec_rdkit2d,
}


def duplicate_groups(vectors: np.ndarray) -> list[list[int]]:
    """Group row indices whose feature vectors are bit-for-bit identical."""
    seen: dict[bytes, list[int]] = defaultdict(list)
    for i, v in enumerate(vectors):
        seen[np.ascontiguousarray(v).tobytes()].append(i)
    return [g for g in seen.values() if len(g) > 1]


def main() -> None:
    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT,
                                             endpoint_filter="aeid_")
    smiles = df["smiles"].astype(str).tolist()
    dtxsid = df["dtxsid"].astype(str).tolist()
    mols = [_mol(s) for s in smiles]
    n = len(mols)
    assert all(m is not None for m in mols), "unparseable SMILES in evaluation set"
    print(f"evaluation set: {n} PFAS x {len(endpoint_ids)} endpoints", flush=True)

    cls = [classify(s) for s in smiles]
    subfam = [c.subfamily for c in cls]
    chain = [c.chain_length for c in cls]

    report: dict = {"n_mols": n, "n_endpoints": len(endpoint_ids)}

    # ---------------------------------------------------------------- (1)
    # Specific claim under test: PFCA homologous series at Morgan r=2 bits.
    # A PFCA is CnF(2n+1)-COOH: a perfluoroalkyl chain terminating in COOH.
    # ------------------------------------------------------------------
    pfca_pat = Chem.MolFromSmarts("[CX3](=O)[OX2H1,OX1-]")
    is_pfca = [
        (subfam[i] == "PFCA")
        or (mols[i].HasSubstructMatch(pfca_pat) and chain[i] >= 3
            and Descriptors.NumAromaticRings(mols[i]) == 0
            and all(a.GetSymbol() in ("C", "F", "O", "H") for a in mols[i].GetAtoms()))
        for i in range(n)
    ]
    pfca_idx = [i for i in range(n) if is_pfca[i]]
    print(f"PFCA-like compounds: {len(pfca_idx)}", flush=True)

    fps_r2 = [fp_morgan_bits(m, 2, 2048) for m in mols]
    pfca_pairs = []
    for a, b in combinations(pfca_idx, 2):
        t = BulkTanimotoSimilarity(fps_r2[a], [fps_r2[b]])[0]
        pfca_pairs.append({
            "i": dtxsid[a], "j": dtxsid[b],
            "smiles_i": smiles[a], "smiles_j": smiles[b],
            "cf_i": chain[a], "cf_j": chain[b],
            "tanimoto_r2_bits": round(float(t), 4),
        })
    identical_pfca = [p for p in pfca_pairs if p["tanimoto_r2_bits"] >= 0.9999]
    report["pfca"] = {
        "n_pfca": len(pfca_idx),
        "n_pairs": len(pfca_pairs),
        "n_identical_pairs_morgan_r2_bits": len(identical_pfca),
        "identical_pairs": identical_pfca,
        "min_cf_among_identical": (
            min(min(p["cf_i"], p["cf_j"]) for p in identical_pfca)
            if identical_pfca else None),
        "mean_tanimoto": round(float(np.mean([p["tanimoto_r2_bits"]
                                              for p in pfca_pairs])), 4)
        if pfca_pairs else None,
    }

    # ---------------------------------------------------------------- (2)
    # How many compounds are indistinguishable under each representation?
    # ------------------------------------------------------------------
    rep_stats = {}
    dup_groups_r2 = None
    for name, fn in REPRESENTATIONS.items():
        V = np.vstack([fn(m) for m in mols])
        groups = duplicate_groups(V)
        n_collided = sum(len(g) for g in groups)
        rep_stats[name] = {
            "dim": int(V.shape[1]),
            "n_duplicate_groups": len(groups),
            "n_compounds_in_duplicate_groups": n_collided,
            "frac_compounds_indistinguishable": round(n_collided / n, 4),
            "largest_group": max((len(g) for g in groups), default=0),
            "groups": [[dtxsid[i] for i in g] for g in groups],
            "group_smiles": [[smiles[i] for i in g] for g in groups],
        }
        if name == "Morgan bits r=2 (2048)":
            dup_groups_r2 = groups
        print(f"  {name:<28s} dim={V.shape[1]:>5d}  "
              f"collided={n_collided:>3d}/{n}  groups={len(groups)}", flush=True)
    report["representations"] = rep_stats

    # ---------------------------------------------------------------- (3)
    # Label contradictions: pairs that are identical under Morgan r=2 bits but
    # carry *different* labels on the same endpoint. Any model that consumes
    # only this representation must get at least one of each such pair wrong.
    # ------------------------------------------------------------------
    Y = df[endpoint_ids].to_numpy(dtype=float)      # -1 == unlabelled
    mask = Y >= 0
    contradictions = 0
    comparable = 0
    eps_with_contradiction = set()
    per_group = []
    for g in (dup_groups_r2 or []):
        gc, gt = 0, 0
        for a, b in combinations(g, 2):
            both = mask[a] & mask[b]
            gt += int(both.sum())
            disagree = both & (Y[a] != Y[b])
            gc += int(disagree.sum())
            for j in np.where(disagree)[0]:
                eps_with_contradiction.add(endpoint_ids[j])
        comparable += gt
        contradictions += gc
        per_group.append({
            "dtxsids": [dtxsid[i] for i in g],
            "smiles": [smiles[i] for i in g],
            "subfamilies": sorted({subfam[i] for i in g}),
            "n_comparable_labels": gt,
            "n_contradictory_labels": gc,
        })
    report["label_contradictions_morgan_r2_bits"] = {
        "n_comparable_label_pairs": comparable,
        "n_contradictory_label_pairs": contradictions,
        "frac_contradictory": round(contradictions / comparable, 4) if comparable else None,
        "n_endpoints_affected": len(eps_with_contradiction),
        "per_group": per_group,
    }

    # ---------------------------------------------------------------- (4)
    # Does the fingerprint encode chain length at all? Spearman between
    # perfluoro chain length and the fingerprint's own similarity structure is
    # awkward to define; instead report, for each representation, whether the
    # PFCA series members are pairwise distinguishable.
    # ------------------------------------------------------------------
    pfca_resolution = {}
    for name, fn in REPRESENTATIONS.items():
        V = np.vstack([fn(mols[i]) for i in pfca_idx])
        groups = duplicate_groups(V)
        collided = sum(len(g) for g in groups)
        pfca_resolution[name] = {
            "n_pfca": len(pfca_idx),
            "n_indistinguishable": collided,
            "frac_indistinguishable": round(collided / max(len(pfca_idx), 1), 4),
        }
    report["pfca_resolution_by_representation"] = pfca_resolution

    (OUTPUTS / "morgan_saturation.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    # ---------------------------------------------------------------- md
    md = ["# Morgan-fingerprint saturation on the 209 evaluation PFAS",
          "",
          "Peer review asked whether 2048-bit Morgan "
          "fingerprints at radius 2 can separate long-chain PFCAs, and if not, "
          "whether the fingerprint baseline is still meaningful.",
          "",
          f"Evaluation set: **{n} PFAS x {len(endpoint_ids)} ToxCast endpoints**.",
          "",
          "## 1. The degeneracy claim, tested directly",
          "",
          f"- PFCA-like compounds in the evaluation set: **{len(pfca_idx)}**",
          f"- Pairs compared: {len(pfca_pairs)}",
          f"- Pairs with Tanimoto **exactly 1.0** under Morgan bits r=2 (2048): "
          f"**{len(identical_pfca)}**",
          ]
    if identical_pfca:
        md += ["",
               "| DTXSID A | DTXSID B | CF chain A | CF chain B | Tanimoto |",
               "|---|---|---:|---:|---:|"]
        for p in identical_pfca[:40]:
            md.append(f"| {p['i']} | {p['j']} | {p['cf_i']} | {p['cf_j']} | "
                      f"{p['tanimoto_r2_bits']:.3f} |")
    md += ["",
           "## 2. Indistinguishable compounds under each representation",
           "",
           "| Representation | dim | compounds in a duplicate group | fraction | largest group |",
           "|---|---:|---:|---:|---:|"]
    for name, s in rep_stats.items():
        md.append(f"| {name} | {s['dim']} | {s['n_compounds_in_duplicate_groups']}/{n} "
                  f"| {s['frac_compounds_indistinguishable']:.3f} | {s['largest_group']} |")

    lc = report["label_contradictions_morgan_r2_bits"]
    md += ["",
           "## 3. Label contradictions forced by the representation",
           "",
           "Pairs of compounds that Morgan bits r=2 maps to the *same* vector but "
           "that carry *different* ToxCast labels. Any classifier reading only this "
           "representation must misclassify at least one member of each such pair.",
           "",
           f"- comparable (both-labelled) pairs within duplicate groups: "
           f"**{lc['n_comparable_label_pairs']}**",
           f"- of which contradictory: **{lc['n_contradictory_label_pairs']}** "
           f"({(lc['frac_contradictory'] or 0):.1%})",
           f"- endpoints affected: **{lc['n_endpoints_affected']}** of {len(endpoint_ids)}",
           "",
           "## 4. PFCA series resolution by representation",
           "",
           "| Representation | PFCA compounds indistinguishable | fraction |",
           "|---|---:|---:|"]
    for name, s in pfca_resolution.items():
        md.append(f"| {name} | {s['n_indistinguishable']}/{s['n_pfca']} "
                  f"| {s['frac_indistinguishable']:.3f} |")
    md += ["", "Generated by `plan_b/scripts/34_morgan_saturation.py`."]

    (OUTPUTS / "MORGAN_SATURATION.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nwrote {OUTPUTS/'MORGAN_SATURATION.md'}", flush=True)


if __name__ == "__main__":
    main()
