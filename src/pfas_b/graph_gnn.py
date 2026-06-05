"""Pure-torch message-passing GNN for PFAS multi-task bioactivity.

A graph-model comparator that sits alongside the Morgan-FP RF/XGBoost
baselines and the MolFormer/ChemBERTa foundation models. Deliberately has
ZERO new dependencies (no torch_geometric / dgl — which have CUDA-version
friction on the RTX 5090 / cu128 box): the message passing is plain torch
index_add_ scatter on RDKit-derived atom/bond features.

Mirrors the foundation-model multi-task setup exactly: same 156-endpoint
shared head (pfas_b.multitask.MultiTaskHead) and same masked BCE loss
(pfas_b.multitask.masked_bce_loss), so the only thing that changes vs the
headline model is the encoder (graph MPNN instead of MolFormer).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger

from pfas_b.multitask import MultiTaskHead, masked_bce_loss

RDLogger.DisableLog("rdApp.*")

# ---- featurization ---------------------------------------------------------
_ATOM_TYPES = ["C", "N", "O", "F", "S", "Cl", "Br", "P", "I", "B", "Si"]
_HYB = [Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
        Chem.HybridizationType.SP3, Chem.HybridizationType.SP3D,
        Chem.HybridizationType.SP3D2]
_BOND_TYPES = [Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
               Chem.BondType.TRIPLE, Chem.BondType.AROMATIC]


def _onehot(x, choices):
    v = [1.0 if x == c else 0.0 for c in choices]
    v.append(1.0 if x not in choices else 0.0)   # "other" bucket
    return v


def atom_features(atom) -> list[float]:
    return (
        _onehot(atom.GetSymbol(), _ATOM_TYPES)            # 12
        + _onehot(atom.GetTotalDegree(), [0, 1, 2, 3, 4, 5])   # 7
        + _onehot(atom.GetFormalCharge(), [-2, -1, 0, 1, 2])   # 6
        + _onehot(atom.GetHybridization(), _HYB)          # 6
        + _onehot(atom.GetTotalNumHs(), [0, 1, 2, 3, 4])  # 6
        + [float(atom.GetIsAromatic()), float(atom.IsInRing())]  # 2
    )


def bond_features(bond) -> list[float]:
    return (
        _onehot(bond.GetBondType(), _BOND_TYPES)          # 5
        + [float(bond.GetIsConjugated()), float(bond.IsInRing())]  # 2
    )


ATOM_DIM = len(atom_features(Chem.MolFromSmiles("CF").GetAtomWithIdx(0)))
BOND_DIM = len(bond_features(Chem.MolFromSmiles("CC").GetBondWithIdx(0)))


def smiles_to_graph(smi: str):
    """Return (x, edge_index, edge_attr) for one molecule, or None."""
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumAtoms() == 0:
        return None
    x = np.array([atom_features(a) for a in m.GetAtoms()], dtype=np.float32)
    src, dst, eattr = [], [], []
    for b in m.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features(b)
        src += [i, j]; dst += [j, i]; eattr += [bf, bf]   # both directions
    if not src:  # single atom (e.g. lone ion) — self loop so MP is defined
        src, dst = [0], [0]
        eattr = [[0.0] * BOND_DIM]
    edge_index = np.array([src, dst], dtype=np.int64)
    edge_attr = np.array(eattr, dtype=np.float32)
    return x, edge_index, edge_attr


def collate(graphs):
    """Batch a list of graphs into flat tensors with a batch-id vector."""
    xs, eis, eas, batch = [], [], [], []
    offset = 0
    for gi, g in enumerate(graphs):
        x, ei, ea = g
        xs.append(x)
        eis.append(ei + offset)
        eas.append(ea)
        batch.append(np.full(x.shape[0], gi, dtype=np.int64))
        offset += x.shape[0]
    return (torch.from_numpy(np.concatenate(xs, 0)),
            torch.from_numpy(np.concatenate(eis, 1)),
            torch.from_numpy(np.concatenate(eas, 0)),
            torch.from_numpy(np.concatenate(batch, 0)))


# ---- model -----------------------------------------------------------------
class GINELayer(nn.Module):
    """GINE-style message passing: aggregate ReLU(h_j + W_e e_ij) over edges."""

    def __init__(self, dim):
        super().__init__()
        self.edge = nn.Linear(BOND_DIM, dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(),
                                 nn.Linear(dim, dim))
        self.eps = nn.Parameter(torch.zeros(1))
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, h, edge_index, edge_attr):
        src, dst = edge_index[0], edge_index[1]
        msg = F.relu(h[src] + self.edge(edge_attr))
        agg = torch.zeros_like(h)
        agg.index_add_(0, dst, msg)
        out = self.mlp((1 + self.eps) * h + agg)
        return F.relu(self.bn(out))


class MPNNEncoder(nn.Module):
    def __init__(self, dim=128, n_layers=4):
        super().__init__()
        self.embed = nn.Linear(ATOM_DIM, dim)
        self.layers = nn.ModuleList([GINELayer(dim) for _ in range(n_layers)])
        self.out_dim = dim * 2   # mean ++ max pool

    def forward(self, x, edge_index, edge_attr, batch, n_graphs):
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h, edge_index, edge_attr)
        dim = h.shape[1]
        mean = torch.zeros(n_graphs, dim, device=h.device)
        cnt = torch.zeros(n_graphs, 1, device=h.device)
        mean.index_add_(0, batch, h)
        cnt.index_add_(0, batch, torch.ones(h.shape[0], 1, device=h.device))
        mean = mean / cnt.clamp_min(1.0)
        mx = torch.full((n_graphs, dim), -1e9, device=h.device)
        mx = mx.index_reduce(0, batch, h, "amax", include_self=True)
        return torch.cat([mean, mx], dim=1)


class MultiTaskGNN(nn.Module):
    def __init__(self, n_endpoints, dim=128, n_layers=4,
                 head_hidden=512, head_dropout=0.1):
        super().__init__()
        self.encoder = MPNNEncoder(dim=dim, n_layers=n_layers)
        self.head = MultiTaskHead(self.encoder.out_dim, n_endpoints,
                                  head_hidden=head_hidden,
                                  head_dropout=head_dropout)

    def forward(self, x, edge_index, edge_attr, batch, n_graphs):
        pooled = self.encoder(x, edge_index, edge_attr, batch, n_graphs)
        return self.head(pooled)
