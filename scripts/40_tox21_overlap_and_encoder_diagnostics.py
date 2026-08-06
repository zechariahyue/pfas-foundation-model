"""Task 40 — two questions raised in peer review.

(A) "Tox21 and ToxCast heavily overlap with each other. Why using Tox21 as
    benchmark?"  ->  quantify the overlap along both axes that matter:
      * assay overlap  -- how many of our 156 ToxCast endpoints are actually
        Tox21-sourced assays, and are the 12 MoleculeNet Tox21 tasks among them?
      * chemical overlap -- how many of the 209 PFAS appear in the MoleculeNet
        Tox21 compound set (InChIKey match)?
    The generalization experiment is a *within-benchmark* interaction test, so
    what would invalidate it is train/test chemical leakage, not shared assay
    technology. This script measures both so the manuscript can say which.

(B) "Can you further discuss what makes ChemBERTa-2 a weaker PFAS encoder? Are
    there any other parameters (maybe the UNK?) to quantify whether a
    representation is a good or bad PFAS encoder rather than just downstream
    AUROC?"  ->  label-free encoder diagnostics computed for MolFormer-XL and
    ChemBERTa-2 on the same 209 PFAS and on a drug-like reference set:
      1. tokenisation      : UNK rate, tokens per heavy atom, vocabulary use
      2. embedding geometry: mean pairwise cosine, effective rank (participation
                             ratio of the covariance spectrum)
      3. chemistry recovery: Spearman(embedding distance, Tanimoto distance);
                             linear probe R^2 for perfluoroalkyl chain length;
                             1-NN subfamily retrieval accuracy
    All are computable without any bioactivity labels, so they are diagnostics a
    practitioner can run before committing to a backbone.

Outputs
-------
plan_b/outputs/tox21_overlap.json / TOX21_OVERLAP.md
plan_b/outputs/encoder_diagnostics.json / ENCODER_DIAGNOSTICS.md
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.DataStructs import BulkTanimotoSimilarity
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_predict
from transformers import AutoModel, AutoTokenizer

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.subfamilies import classify  # noqa: E402

RDLogger.DisableLog("rdApp.*")

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
INVITRODB = PROJECT / "plan_b/data_cache/invitrodb"
TOX21 = PROJECT / "datasets/moleculenet/tox21.csv.gz"
OUTPUTS = PROJECT / "plan_b/outputs"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
BACKBONES = {
    "MolFormer-XL": "ibm/MoLFormer-XL-both-10pct",
    "ChemBERTa-2": "DeepChem/ChemBERTa-77M-MLM",
}
N_REF = 1000
SEED = 42


# ==========================================================================
# (A) Tox21 / ToxCast overlap
# ==========================================================================
def part_a(smiles: list[str], endpoint_ids: list[str]) -> dict:
    ace = pd.read_parquet(INVITRODB / "assay_component_endpoint.parquet")
    ace["aeid"] = ace["aeid"].astype(str)
    ours = [e.replace("aeid_", "") for e in endpoint_ids]
    sub = ace[ace["aeid"].isin(ours)][["aeid", "assay_component_endpoint_name"]]
    names = sub["assay_component_endpoint_name"].astype(str)
    is_tox21 = names.str.upper().str.startswith("TOX21_")
    n_matched = len(sub)

    with gzip.open(TOX21, "rt") as fh:
        t21 = pd.read_csv(fh)
    smi_col = "smiles" if "smiles" in t21.columns else t21.columns[-1]
    task_cols = [c for c in t21.columns
                 if c not in (smi_col, "mol_id") and t21[c].dtype != object]

    # Which MoleculeNet Tox21 task names appear among the 156 endpoint names?
    task_hits = {}
    upper = names.str.upper().tolist()
    for tk in task_cols:
        key = tk.upper().replace("-", "_")
        task_hits[tk] = int(sum(1 for u in upper if key in u.replace("-", "_")))

    def ik(s):
        m = Chem.MolFromSmiles(str(s))
        return None if m is None else Chem.MolToInchiKey(m)

    pfas_ik = {k for k in (ik(s) for s in smiles) if k}
    t21_ik = {k for k in (ik(s) for s in t21[smi_col].astype(str)) if k}
    shared = pfas_ik & t21_ik

    return {
        "n_our_endpoints": len(endpoint_ids),
        "n_endpoints_matched_in_invitrodb": n_matched,
        "n_endpoints_that_are_tox21_assays": int(is_tox21.sum()),
        "frac_endpoints_tox21": float(is_tox21.mean()) if n_matched else None,
        "moleculenet_tox21_tasks": task_cols,
        "moleculenet_task_name_hits_among_our_endpoints": task_hits,
        "n_moleculenet_tox21_compounds": len(t21),
        "n_pfas_inchikeys": len(pfas_ik),
        "n_shared_compounds_pfas_vs_moleculenet_tox21": len(shared),
        "frac_of_209_present_in_moleculenet_tox21": len(shared) / max(len(pfas_ik), 1),
        "shared_inchikeys": sorted(shared),
    }


# ==========================================================================
# (B) Encoder diagnostics
# ==========================================================================
@torch.no_grad()
def embed(name: str, path: str, smiles: list[str], max_len: int = 202):
    tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
    mdl = AutoModel.from_pretrained(path, trust_remote_code=True).to(DEVICE).eval()
    embs, tok_stats = [], []
    unk_id = tok.unk_token_id
    used_vocab = set()
    for i in range(0, len(smiles), 64):
        chunk = smiles[i:i + 64]
        enc = tok(chunk, padding=True, truncation=True, max_length=max_len,
                  return_tensors="pt")
        ids = enc["input_ids"]
        am = enc["attention_mask"]
        for r in range(ids.shape[0]):
            real = ids[r][am[r] > 0]
            used_vocab.update(int(x) for x in real)
            tok_stats.append({
                "n_tokens": int(am[r].sum()),
                "n_unk": int((real == unk_id).sum()) if unk_id is not None else 0,
            })
        out = mdl(**{k: v.to(DEVICE) for k, v in enc.items()})
        h = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        mask = am.to(DEVICE).unsqueeze(-1).float()
        # mean pooling over real tokens (backbone-agnostic; CLS semantics differ)
        embs.append(((h * mask).sum(1) / mask.sum(1)).float().cpu().numpy())
    del mdl
    torch.cuda.empty_cache()
    return np.vstack(embs), tok_stats, len(used_vocab), tok.vocab_size


def effective_rank(X: np.ndarray) -> float:
    """Participation ratio of the covariance spectrum: (sum l)^2 / sum l^2."""
    Xc = X - X.mean(0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False) ** 2
    return float(s.sum() ** 2 / max((s ** 2).sum(), 1e-12))


def mean_pairwise_cosine(X: np.ndarray) -> float:
    Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
    C = Xn @ Xn.T
    iu = np.triu_indices(len(X), k=1)
    return float(C[iu].mean())


def part_b(smiles: list[str], ref_smiles: list[str]) -> dict:
    cls = [classify(s) for s in smiles]
    chain = np.array([c.chain_length for c in cls], dtype=float)
    subfam = np.array([c.subfamily for c in cls])
    fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)
           for s in smiles]
    n = len(smiles)
    iu = np.triu_indices(n, k=1)
    tan = np.zeros((n, n))
    for i in range(1, n):
        tan[i, :i] = BulkTanimotoSimilarity(fps[i], fps[:i])
    tan = tan + tan.T
    tan_d = 1.0 - tan[iu]
    heavy = np.array([Chem.MolFromSmiles(s).GetNumHeavyAtoms() for s in smiles],
                     dtype=float)

    out = {}
    for name, path in BACKBONES.items():
        print(f"  embedding with {name} ...", flush=True)
        X, ts, used, vsz = embed(name, path, smiles)
        Xr, tsr, used_r, _ = embed(name, path, ref_smiles)

        ntok = np.array([t["n_tokens"] for t in ts], dtype=float)
        nunk = np.array([t["n_unk"] for t in ts], dtype=float)
        ntok_r = np.array([t["n_tokens"] for t in tsr], dtype=float)
        nunk_r = np.array([t["n_unk"] for t in tsr], dtype=float)

        # embedding geometry
        cos = mean_pairwise_cosine(X)
        erank = effective_rank(X)

        # chemistry recovery
        Xn = X / np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-12)
        emb_d = 1.0 - (Xn @ Xn.T)[iu]
        rho, _ = spearmanr(emb_d, tan_d)

        pred = cross_val_predict(RidgeCV(alphas=np.logspace(-3, 3, 13)),
                                 X, chain, cv=5)
        ss_res = float(((chain - pred) ** 2).sum())
        ss_tot = float(((chain - chain.mean()) ** 2).sum())
        r2_chain = 1.0 - ss_res / max(ss_tot, 1e-12)

        C = Xn @ Xn.T
        np.fill_diagonal(C, -np.inf)
        nn = C.argmax(axis=1)
        knn_subfam = float((subfam[nn] == subfam).mean())

        out[name] = {
            "embedding_dim": int(X.shape[1]),
            "tokenisation": {
                "pfas_unk_rate": float(nunk.sum() / ntok.sum()),
                "reference_unk_rate": float(nunk_r.sum() / ntok_r.sum()),
                "pfas_tokens_per_heavy_atom": float((ntok / heavy).mean()),
                "pfas_mean_tokens": float(ntok.mean()),
                "vocab_size": int(vsz),
                "distinct_tokens_used_on_pfas": int(used),
                "distinct_tokens_used_on_reference": int(used_r),
                "vocab_utilisation_pfas": float(used / max(vsz, 1)),
            },
            "embedding_geometry": {
                "mean_pairwise_cosine": cos,
                "effective_rank": erank,
                "effective_rank_fraction_of_dim": erank / X.shape[1],
            },
            "chemistry_recovery": {
                "spearman_embedding_vs_tanimoto_distance": float(rho),
                "chain_length_linear_probe_r2_cv5": float(r2_chain),
                "nn_subfamily_retrieval_accuracy": knn_subfam,
            },
        }
        print(f"    {name}: cos {cos:.3f}  erank {erank:.1f}  "
              f"rho {rho:.3f}  chainR2 {r2_chain:.3f}  1NN-subfam {knn_subfam:.3f}",
              flush=True)
    return out


def main() -> None:
    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT,
                                             endpoint_filter="aeid_")
    smiles = df["smiles"].astype(str).tolist()

    print("(A) Tox21 / ToxCast overlap ...", flush=True)
    a = part_a(smiles, endpoint_ids)
    (OUTPUTS / "tox21_overlap.json").write_text(json.dumps(a, indent=2),
                                                encoding="utf-8")
    md = ["# Tox21 vs ToxCast overlap",
          "",
          "Added during peer review.",
          "",
          "## Assay axis",
          "",
          f"- our endpoints: **{a['n_our_endpoints']}**, of which "
          f"{a['n_endpoints_matched_in_invitrodb']} resolve in invitroDB v4.3",
          f"- endpoints that are Tox21-sourced assays: "
          f"**{a['n_endpoints_that_are_tox21_assays']}** "
          f"({(a['frac_endpoints_tox21'] or 0):.1%})",
          "",
          "MoleculeNet Tox21 task names matched against our endpoint names:",
          "",
          "| MoleculeNet task | matching endpoints among our 156 |",
          "|---|---:|"]
    for k, v in a["moleculenet_task_name_hits_among_our_endpoints"].items():
        md.append(f"| {k} | {v} |")
    md += ["",
           "## Chemical axis (the one that could cause leakage)",
           "",
           f"- MoleculeNet Tox21 compounds: {a['n_moleculenet_tox21_compounds']:,}",
           f"- our PFAS with a resolvable InChIKey: {a['n_pfas_inchikeys']}",
           f"- **shared compounds: {a['n_shared_compounds_pfas_vs_moleculenet_tox21']}** "
           f"({a['frac_of_209_present_in_moleculenet_tox21']:.1%} of the 209)",
           "",
           "Generated by `plan_b/scripts/40_tox21_overlap_and_encoder_diagnostics.py`."]
    (OUTPUTS / "TOX21_OVERLAP.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:14]), flush=True)

    print("\n(B) encoder diagnostics ...", flush=True)
    with gzip.open(TOX21, "rt") as fh:
        t = pd.read_csv(fh)
    smi_col = "smiles" if "smiles" in t.columns else t.columns[-1]
    rng = np.random.default_rng(SEED)
    ref = [s for s in t[smi_col].astype(str).tolist()
           if Chem.MolFromSmiles(s) is not None]
    rng.shuffle(ref)
    ref = ref[:N_REF]

    b = part_b(smiles, ref)
    (OUTPUTS / "encoder_diagnostics.json").write_text(json.dumps(b, indent=2),
                                                      encoding="utf-8")

    md = ["# Label-free encoder diagnostics on the 209 PFAS",
          "",
          "What makes one backbone a better or worse PFAS encoder "
          "than another, measured without reference to downstream AUROC.",
          "",
          f"Drug-like reference set: {len(ref)} MoleculeNet Tox21 compounds.",
          "",
          "| Diagnostic | " + " | ".join(b.keys()) + " |",
          "|---|" + "---:|" * len(b)]
    def row(label, path, fmt="{:.3f}"):
        vals = []
        for k in b:
            v = b[k]
            for p in path:
                v = v[p]
            vals.append(fmt.format(v) if isinstance(v, float) else str(v))
        md.append(f"| {label} | " + " | ".join(vals) + " |")

    row("embedding dimension", ["embedding_dim"], "{}")
    row("UNK rate on PFAS", ["tokenisation", "pfas_unk_rate"], "{:.5f}")
    row("UNK rate on drug-like reference", ["tokenisation", "reference_unk_rate"], "{:.5f}")
    row("tokens per heavy atom (PFAS)", ["tokenisation", "pfas_tokens_per_heavy_atom"])
    row("distinct tokens used on PFAS", ["tokenisation", "distinct_tokens_used_on_pfas"], "{}")
    row("vocabulary size", ["tokenisation", "vocab_size"], "{}")
    row("mean pairwise cosine (lower = less collapsed)",
        ["embedding_geometry", "mean_pairwise_cosine"])
    row("effective rank of embedding covariance",
        ["embedding_geometry", "effective_rank"], "{:.1f}")
    row("Spearman(embedding distance, Tanimoto distance)",
        ["chemistry_recovery", "spearman_embedding_vs_tanimoto_distance"])
    row("chain-length linear probe R^2 (5-fold)",
        ["chemistry_recovery", "chain_length_linear_probe_r2_cv5"])
    row("1-NN subfamily retrieval accuracy",
        ["chemistry_recovery", "nn_subfamily_retrieval_accuracy"])
    md += ["", "Generated by "
           "`plan_b/scripts/40_tox21_overlap_and_encoder_diagnostics.py`."]
    (OUTPUTS / "ENCODER_DIAGNOSTICS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
