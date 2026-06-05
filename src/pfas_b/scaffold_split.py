"""Cluster-stratified k-fold CV for chemistry datasets.

Two splitters live here:

* `ScaffoldKFold` — the classic Murcko-scaffold-out splitter. Useful for
  drug-like molecules. **Falls back to ButinaKFold automatically when
  too few scaffolds exist** (which happens for PFAS — 89% of PFAS have
  empty Murcko scaffolds because they're linear chains).

* `ButinaKFold` — Tanimoto-Butina clustering on ECFP4 with a configurable
  similarity threshold. The standard scaffold-out replacement for any
  chemistry dataset where Murcko is degenerate.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Iterator, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.DataStructs import BulkTanimotoSimilarity
from rdkit.ML.Cluster import Butina

RDLogger.DisableLog("rdApp.*")


def murcko_scaffold(smiles: str, include_chirality: bool = False) -> str:
    """Return the Murcko scaffold SMILES for `smiles`, or '' if RDKit fails."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return ""
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(
            mol=mol, includeChirality=include_chirality
        )
    except Exception:
        return ""


def _balance_groups_into_folds(groups: list[list[int]], n_folds: int,
                                rng: np.random.Generator) -> list[list[int]]:
    """Largest-first round-robin onto the smallest-running fold."""
    groups = sorted(groups, key=lambda g: (len(g), rng.random()), reverse=True)
    fold_assignments: list[list[int]] = [[] for _ in range(n_folds)]
    fold_sizes: list[int] = [0] * n_folds
    for g in groups:
        target = int(np.argmin(fold_sizes))
        fold_assignments[target].extend(g)
        fold_sizes[target] += len(g)
    return fold_assignments


@dataclass
class ButinaKFold:
    """Tanimoto-Butina cluster-out k-fold CV on ECFP4 fingerprints.

    For each pair of mols with similarity >= `cutoff`, they share a cluster.
    Default cutoff 0.6 is the de-facto standard for "structurally similar".
    For PFAS we recommend 0.55 - 0.65.
    """

    n_folds: int = 5
    seed: int = 42
    cutoff: float = 0.6
    fp_radius: int = 2
    fp_bits: int = 2048

    def _fingerprint(self, smi: str):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            return None
        return AllChem.GetMorganFingerprintAsBitVect(
            mol, radius=self.fp_radius, nBits=self.fp_bits
        )

    def split(self, smiles: Sequence[str]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        rng = np.random.default_rng(self.seed)
        smiles = list(smiles)
        fps = [self._fingerprint(s) for s in smiles]
        valid_idx = [i for i, fp in enumerate(fps) if fp is not None]
        valid_fps = [fps[i] for i in valid_idx]

        # Pairwise distance matrix in lower-triangle-flat form for Butina
        n = len(valid_fps)
        dists: list[float] = []
        for i in range(1, n):
            sims = BulkTanimotoSimilarity(valid_fps[i], valid_fps[:i])
            dists.extend(1.0 - s for s in sims)

        clusters_local = Butina.ClusterData(
            dists, n, 1.0 - self.cutoff, isDistData=True
        )
        # Map local indices back to global mol indices, also push any
        # unparseable mol into a singleton cluster.
        groups: list[list[int]] = [[valid_idx[i] for i in cluster]
                                    for cluster in clusters_local]
        invalid = [i for i, fp in enumerate(fps) if fp is None]
        for i in invalid:
            groups.append([i])

        fold_assignments = _balance_groups_into_folds(groups, self.n_folds, rng)

        all_idx = np.arange(len(smiles))
        for k in range(self.n_folds):
            val = np.array(sorted(fold_assignments[k]), dtype=np.int64)
            train = np.setdiff1d(all_idx, val, assume_unique=True)
            yield train, val


@dataclass
class ScaffoldKFold:
    """Murcko-scaffold-out k-fold CV.

    Auto-falls-back to `ButinaKFold(cutoff=0.6)` when the dataset has fewer
    than `min_scaffolds` distinct non-empty scaffolds (typical for linear
    chemistries like PFAS where most mols have an empty Murcko scaffold).
    """

    n_folds: int = 5
    seed: int = 42
    include_chirality: bool = False
    min_scaffolds: int = 30
    auto_fallback: bool = True
    butina_cutoff: float = 0.6

    def split(self, smiles: Sequence[str]) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        smiles = list(smiles)
        rng = np.random.default_rng(self.seed)

        scaffolds: dict[str, list[int]] = defaultdict(list)
        for i, smi in enumerate(smiles):
            scaf = murcko_scaffold(smi, include_chirality=self.include_chirality)
            scaffolds[scaf].append(i)

        n_nonempty = sum(1 for k in scaffolds if k)
        if self.auto_fallback and n_nonempty < self.min_scaffolds:
            print(f"[ScaffoldKFold] only {n_nonempty} non-empty Murcko "
                  f"scaffolds < min_scaffolds={self.min_scaffolds}; "
                  f"falling back to ButinaKFold(cutoff={self.butina_cutoff})",
                  flush=True)
            yield from ButinaKFold(
                n_folds=self.n_folds, seed=self.seed,
                cutoff=self.butina_cutoff,
            ).split(smiles)
            return

        fold_assignments = _balance_groups_into_folds(
            list(scaffolds.values()), self.n_folds, rng,
        )
        all_idx = np.arange(len(smiles))
        for k in range(self.n_folds):
            val = np.array(sorted(fold_assignments[k]), dtype=np.int64)
            train = np.setdiff1d(all_idx, val, assume_unique=True)
            yield train, val
