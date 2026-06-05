"""Multi-task model + dataset for Stage-2 fine-tune.

The label tensor is intentionally sparse — most PFAS aren't tested on most
endpoints. We track per-(mol, endpoint) presence with a binary mask and
only contribute to the loss for entries where the mask is 1.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset


@dataclass
class MultiTaskBatch:
    input_ids: torch.Tensor          # (B, L)
    attention_mask: torch.Tensor     # (B, L)
    labels: torch.Tensor             # (B, K) float, 0/1 where mask==1
    label_mask: torch.Tensor         # (B, K) float, 1 if labelled else 0


def load_multitask_labels(
    labels_dir: Path,
    pfasstruct_csv: Path,
    endpoint_filter: str = "aeid_",
) -> tuple[pd.DataFrame, list[str]]:
    """Build the (n_mols x n_endpoints) sparse label matrix.

    Returns:
        df  — columns: dtxsid, smiles, then one column per endpoint with
              float labels; -1 indicates "not labelled" (used to build mask)
        endpoint_ids — column order
    """
    pfas = pd.read_csv(pfasstruct_csv, low_memory=False)
    pfas.columns = [c.replace("﻿", "") for c in pfas.columns]
    if pfas["DTXSID"].iloc[0].startswith("http"):
        pfas["DTXSID"] = pfas["DTXSID"].str.rsplit("/", n=1).str[-1]
    smi_lookup = dict(zip(pfas["DTXSID"], pfas["SMILES"]))

    endpoint_ids: list[str] = []
    per_ep_labels: dict[str, dict[str, float]] = {}
    for csv in sorted(Path(labels_dir).glob("*.csv")):
        if endpoint_filter and endpoint_filter not in csv.stem:
            continue
        df = pd.read_csv(csv)
        df.columns = [c.lower() for c in df.columns]
        if not {"dtxsid", "label"}.issubset(df.columns):
            continue
        ep_id = csv.stem
        endpoint_ids.append(ep_id)
        per_ep_labels[ep_id] = dict(zip(df["dtxsid"], df["label"]))

    # Keep only mols that appear in at least one endpoint
    union_dtxsids = set()
    for d in per_ep_labels.values():
        union_dtxsids.update(d.keys())
    union_dtxsids = sorted(union_dtxsids & set(smi_lookup.keys()))

    rows = []
    for dtx in union_dtxsids:
        row = {"dtxsid": dtx, "smiles": smi_lookup[dtx]}
        for ep_id in endpoint_ids:
            row[ep_id] = per_ep_labels[ep_id].get(dtx, -1.0)
        rows.append(row)

    out_df = pd.DataFrame(rows)
    return out_df, endpoint_ids


class MultiTaskSmilesDataset(Dataset):
    """Tokenise on the fly; emit (ids, mask, labels, label_mask)."""

    def __init__(self, smiles: Sequence[str], labels: np.ndarray,
                 tokenizer, max_length: int):
        self.smiles = list(smiles)
        self.labels = labels.astype(np.float32)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.smiles)

    def __getitem__(self, idx: int) -> dict:
        enc = self.tokenizer(
            self.smiles[idx],
            truncation=True, padding="max_length",
            max_length=self.max_length,
            return_tensors="pt",
        )
        labels = self.labels[idx]
        label_mask = (labels >= 0.0).astype(np.float32)
        labels = np.where(label_mask > 0, labels, 0.0).astype(np.float32)
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "labels": torch.from_numpy(labels),
            "label_mask": torch.from_numpy(label_mask),
        }


class MultiTaskHead(nn.Module):
    """Shared backbone embedding -> per-endpoint MLP heads."""

    def __init__(self, hidden_dim: int, n_endpoints: int,
                 head_hidden: int = 512, head_dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(head_dropout)
        self.shared = nn.Sequential(
            nn.Linear(hidden_dim, head_hidden),
            nn.GELU(),
            nn.Dropout(head_dropout),
        )
        # One linear per endpoint — implemented as a single matmul to keep
        # backward fast when n_endpoints is large.
        self.heads = nn.Linear(head_hidden, n_endpoints)

    def forward(self, pooled: torch.Tensor) -> torch.Tensor:
        return self.heads(self.shared(self.dropout(pooled)))


class MultiTaskMolFormer(nn.Module):
    """Backbone (frozen optionally) + multi-task heads.

    Forward returns logits (B, K). Loss is computed externally with the
    masked BCEWithLogitsLoss helper below.
    """

    def __init__(self, backbone, n_endpoints: int,
                 head_hidden: int = 512, head_dropout: float = 0.1,
                 pooling: str = "cls"):
        super().__init__()
        self.backbone = backbone
        self.pooling = pooling
        hidden_dim = backbone.config.hidden_size
        self.head = MultiTaskHead(hidden_dim, n_endpoints,
                                  head_hidden=head_hidden,
                                  head_dropout=head_dropout)

    def freeze_backbone(self, freeze: bool = True) -> None:
        for p in self.backbone.parameters():
            p.requires_grad = not freeze

    def pool(self, last_hidden: torch.Tensor,
             attention_mask: torch.Tensor) -> torch.Tensor:
        if self.pooling == "cls":
            return last_hidden[:, 0, :]
        # mean pooling over non-pad tokens
        m = attention_mask.unsqueeze(-1).float()
        s = (last_hidden * m).sum(dim=1)
        n = m.sum(dim=1).clamp_min(1.0)
        return s / n

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.backbone(input_ids=input_ids,
                            attention_mask=attention_mask,
                            output_hidden_states=False)
        last = out.last_hidden_state if hasattr(out, "last_hidden_state") \
            else out[0]
        pooled = self.pool(last, attention_mask)
        return self.head(pooled)


def masked_bce_loss(logits: torch.Tensor, labels: torch.Tensor,
                    label_mask: torch.Tensor) -> torch.Tensor:
    """Mean BCE-with-logits over the labelled (mask==1) entries only."""
    raw = F.binary_cross_entropy_with_logits(
        logits, labels, reduction="none"
    )
    n = label_mask.sum().clamp_min(1.0)
    return (raw * label_mask).sum() / n
