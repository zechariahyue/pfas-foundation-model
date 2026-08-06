"""Task 37 — chemical space / clustering and applicability domain.

Peer review asked whether the Tanimoto-Butina clustering used for cross-validation
relates to PFAS-vs-non-PFAS separation, and asks for a chemical-space plot with
both the clustering and a PFAS/non-PFAS labelling. peer review asked for an
applicability-domain (AD) analysis, which the submitted manuscript lacked.

Analyses
--------
A. Chemical space. t-SNE of Morgan-count space over the 209 evaluation PFAS, a
   random sample of non-PFAS Tox21 compounds, and a random sample of the wider
   21k-compound PFASSTRUCT library. Panels: (a) PFAS vs non-PFAS, (b) the 209
   coloured by cross-validation fold, (c) the 209 coloured by subfamily.
   Also a quantitative separation statistic (silhouette / nearest-neighbour
   purity) so the claim does not rest on a projection.

B. Applicability domain of the headline model. For every held-out compound in
   every fold, the similarity to its training fold (max and mean-top-5 Tanimoto,
   plus MolFormer embedding cosine if the cached embeddings exist) defines an AD
   distance. Held-out compounds are binned by AD distance and per-bin AUROC is
   computed from the saved fold predictions -- i.e. does accuracy decay outside
   the domain, and where should a practitioner stop trusting the model?

C. Practical AD coverage. What fraction of the 21k PFASSTRUCT library falls
   inside the AD defined by the 209 training compounds?

Outputs
-------
plan_b/outputs/applicability_domain.json
plan_b/outputs/APPLICABILITY_DOMAIN.md
paper/figures/fig6_chemspace.pdf
paper/figures/fig7_applicability.pdf
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.DataStructs import BulkTanimotoSimilarity
from sklearn.manifold import TSNE
from sklearn.metrics import roc_auc_score

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
sys.path.insert(0, str(PROJECT / "paper/figures"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402
from pfas_b.subfamilies import classify  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402
from paper_plot_style import COLORS  # noqa: E402

RDLogger.DisableLog("rdApp.*")

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
TOX21 = PROJECT / "datasets/moleculenet/tox21.csv.gz"
OUTPUTS = PROJECT / "plan_b/outputs"
FIG_DIR = PROJECT / "paper/figures"
SEED = 42
RNG = np.random.default_rng(SEED)
N_NONPFAS = 1500
N_LIBRARY = 1500


def fp(smi: str):
    m = Chem.MolFromSmiles(smi)
    return None if m is None else AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048)


def fp_array(fps) -> np.ndarray:
    from rdkit.DataStructs import ConvertToNumpyArray
    X = np.zeros((len(fps), 2048), dtype=np.float32)
    for i, f in enumerate(fps):
        ConvertToNumpyArray(f, X[i])
    return X


def load_nonpfas(pfas_inchikeys: set[str], pfas_smiles: set[str]) -> list[str]:
    with gzip.open(TOX21, "rt") as fh:
        t = pd.read_csv(fh)
    col = "smiles" if "smiles" in t.columns else t.columns[-1]
    smis = [s for s in t[col].astype(str).tolist() if s and s != "nan"]
    out = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        if s in pfas_smiles:
            continue
        ik = Chem.MolToInchiKey(m)
        if ik in pfas_inchikeys:
            continue
        # Exclude anything with a perfluoroalkyl motif so the "non-PFAS" class
        # really is non-PFAS (OECD 2021: at least one -CF2- or -CF3 carbon).
        if m.HasSubstructMatch(Chem.MolFromSmarts("[CX4]([F])([F])")):
            continue
        out.append(s)
    RNG.shuffle(out)
    return out[:N_NONPFAS]


def nn_purity(X: np.ndarray, y: np.ndarray) -> float:
    """Fraction of points whose nearest neighbour (Tanimoto) shares its label."""
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=2, metric="jaccard").fit(X)
    _, idx = nn.kneighbors(X)
    return float((y[idx[:, 1]] == y).mean())


def main() -> None:
    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT,
                                             endpoint_filter="aeid_")
    smiles = df["smiles"].astype(str).tolist()
    n = len(smiles)
    K = len(endpoint_ids)
    subfam = np.array([classify(s).subfamily for s in smiles])
    splits = list(ScaffoldKFold(n_folds=5, seed=SEED).split(smiles))
    fold_of = np.empty(n, dtype=int)
    for f, (_, va) in enumerate(splits):
        fold_of[va] = f

    fps = [fp(s) for s in smiles]
    assert all(f is not None for f in fps)

    report: dict = {"n_eval_pfas": n, "n_endpoints": K}

    # =================================================================== (A)
    lib = pd.read_csv(PFASSTRUCT, low_memory=False)
    lib.columns = [c.replace("\ufeff", "") for c in lib.columns]
    lib_smiles = [s for s in lib["SMILES"].astype(str).tolist()
                  if s and s != "nan"]
    eval_set = set(smiles)
    lib_only = [s for s in lib_smiles if s not in eval_set]
    RNG.shuffle(lib_only)
    lib_sample = lib_only[:N_LIBRARY]

    inchikeys = set()
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        if m is not None:
            inchikeys.add(Chem.MolToInchiKey(m))
    nonpfas = load_nonpfas(inchikeys, eval_set)
    print(f"chemical space: {n} eval PFAS + {len(lib_sample)} library PFAS + "
          f"{len(nonpfas)} non-PFAS", flush=True)

    all_smiles = smiles + lib_sample + nonpfas
    group = np.array(["eval PFAS"] * n + ["PFASSTRUCT library"] * len(lib_sample)
                     + ["non-PFAS (Tox21)"] * len(nonpfas))
    all_fps = [fp(s) for s in all_smiles]
    keep = [i for i, f in enumerate(all_fps) if f is not None]
    all_smiles = [all_smiles[i] for i in keep]
    group = group[keep]
    all_fps = [all_fps[i] for i in keep]
    X = fp_array(all_fps)

    is_pfas = (group != "non-PFAS (Tox21)").astype(int)
    purity = nn_purity(X, is_pfas)
    report["chemical_space"] = {
        "n_eval_pfas": n, "n_library_pfas": int((group == "PFASSTRUCT library").sum()),
        "n_non_pfas": int((group == "non-PFAS (Tox21)").sum()),
        "nearest_neighbour_pfas_vs_nonpfas_purity": purity,
        "note": "1.0 means every compound's nearest neighbour in Morgan space "
                "shares its PFAS/non-PFAS status.",
    }
    print(f"  PFAS/non-PFAS nearest-neighbour purity: {purity:.3f}", flush=True)

    print("  running t-SNE ...", flush=True)
    emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED,
               metric="jaccard", max_iter=1000).fit_transform(X)

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.8))
    ax = axes[0]
    for g, c, mk, z in (("non-PFAS (Tox21)", "#BBBBBB", "o", 1),
                        ("PFASSTRUCT library", COLORS[5], "o", 2),
                        ("eval PFAS", COLORS[0], "^", 3)):
        m = group == g
        ax.scatter(emb[m, 0], emb[m, 1], s=6 if g != "eval PFAS" else 16,
                   c=c, marker=mk, linewidths=0, alpha=0.7, label=g, zorder=z)
    ax.set_title("(a) PFAS vs non-PFAS")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), frameon=False,
              markerscale=2.2, fontsize=8, ncol=3, columnspacing=1.0,
              handletextpad=0.3)
    ax.set_xticks([]); ax.set_yticks([])

    ev = emb[:n]
    ax = axes[1]
    for f in range(5):
        m = fold_of == f
        ax.scatter(ev[m, 0], ev[m, 1], s=18, c=COLORS[f], marker="o",
                   linewidths=0, alpha=0.85, label=f"fold {f+1}")
    ax.set_title("(b) 209 PFAS by cluster-out fold")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.22), frameon=False,
              ncol=5, fontsize=8, markerscale=1.6, columnspacing=0.8,
              handletextpad=0.3)
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[2]
    fams = [s for s in ["PFCA", "PFSA", "PFECA", "FTOH", "FOSA_FOSE",
                        "UVCB_PROFLUO", "OTHER"] if (subfam == s).any()]
    markers = ["o", "s", "^", "D", "v", "P", "X", "*"]
    for i, s in enumerate(fams):
        m = subfam == s
        ax.scatter(ev[m, 0], ev[m, 1], s=18, c=COLORS[i % len(COLORS)],
                   marker=markers[i % len(markers)], linewidths=0, alpha=0.85,
                   label=s.replace("_", "/"))
    ax.set_title("(c) 209 PFAS by subfamily")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.30), frameon=False,
              ncol=4, fontsize=7.5, markerscale=1.6, columnspacing=0.7,
              handletextpad=0.3)
    ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIG_DIR / "fig6_chemspace.pdf")
    print(f"  wrote {FIG_DIR/'fig6_chemspace.pdf'}", flush=True)
    plt.close(fig)

    # =================================================================== (B)
    ad_dist, ad_fold, ad_idx = [], [], []
    for f, (tr, va) in enumerate(splits):
        tr_fps = [fps[i] for i in tr]
        for i in va:
            sims = np.array(BulkTanimotoSimilarity(fps[i], tr_fps))
            top5 = np.sort(sims)[-5:]
            ad_dist.append({"max_sim": float(sims.max()),
                            "mean_top5_sim": float(top5.mean())})
            ad_fold.append(f)
            ad_idx.append(int(i))
    ad = pd.DataFrame(ad_dist)
    ad["fold"] = ad_fold
    ad["idx"] = ad_idx
    ad["smiles"] = [smiles[i] for i in ad_idx]
    ad["subfamily"] = [subfam[i] for i in ad_idx]

    # Per-compound predictions from the headline model, keyed by global index
    logit, label, lmask = {}, {}, {}
    for f in range(5):
        d = np.load(OUTPUTS / f"molformer_no_da_ft/fold_{f}_predictions.npz")
        for r, gi in enumerate(d["val_idx"]):
            logit[int(gi)] = d["logits"][r]
            label[int(gi)] = d["labels"][r]
            lmask[int(gi)] = d["label_mask"][r]

    def auroc_for(indices: list[int]) -> tuple[float | None, int]:
        """Pooled per-endpoint AUROC restricted to a compound subset."""
        vals = []
        by_fold: dict[int, list[int]] = {}
        for i in indices:
            by_fold.setdefault(int(fold_of[i]), []).append(i)
        for f, ids in by_fold.items():
            L = np.vstack([logit[i] for i in ids])
            Y = np.vstack([label[i] for i in ids])
            M = np.vstack([lmask[i] for i in ids])
            for k in range(K):
                m = M[:, k] > 0
                if m.sum() < 5 or len(np.unique(Y[m, k])) < 2:
                    continue
                vals.append(roc_auc_score(Y[m, k], L[m, k]))
        return (float(np.mean(vals)) if vals else None), len(vals)

    qs = np.quantile(ad["mean_top5_sim"], [0.25, 0.5, 0.75])
    bins = [
        ("Q1 (least similar to training)", ad["mean_top5_sim"] <= qs[0]),
        ("Q2", (ad["mean_top5_sim"] > qs[0]) & (ad["mean_top5_sim"] <= qs[1])),
        ("Q3", (ad["mean_top5_sim"] > qs[1]) & (ad["mean_top5_sim"] <= qs[2])),
        ("Q4 (most similar to training)", ad["mean_top5_sim"] > qs[2]),
    ]
    bin_rows = []
    for name, sel in bins:
        ids = ad.loc[sel, "idx"].tolist()
        au, nev = auroc_for(ids)
        bin_rows.append({
            "bin": name, "n_compounds": int(sel.sum()),
            "mean_top5_sim_range": [float(ad.loc[sel, "mean_top5_sim"].min()),
                                    float(ad.loc[sel, "mean_top5_sim"].max())],
            "macro_auroc": au, "n_evaluable_endpoint_folds": nev,
        })
        print(f"  AD {name:<32s} n={sel.sum():>3d}  AUROC={au}", flush=True)

    # Fixed thresholds a practitioner can actually apply
    thr_rows = []
    for thr in (0.3, 0.4, 0.5, 0.6, 0.7):
        sel = ad["mean_top5_sim"] >= thr
        au, nev = auroc_for(ad.loc[sel, "idx"].tolist())
        thr_rows.append({"threshold_mean_top5_tanimoto": thr,
                         "n_compounds_inside": int(sel.sum()),
                         "frac_inside": float(sel.mean()),
                         "macro_auroc_inside": au})
    report["applicability_domain"] = {
        "definition": "mean Tanimoto (ECFP4, 2048 bit) to the five nearest "
                      "training-fold compounds, computed per held-out compound "
                      "under the same 5-fold cluster-out split as Table 1",
        "overall_mean_top5_sim": float(ad["mean_top5_sim"].mean()),
        "overall_max_sim": float(ad["max_sim"].mean()),
        "quartile_bins": bin_rows,
        "fixed_thresholds": thr_rows,
        "by_subfamily": ad.groupby("subfamily")["mean_top5_sim"]
                          .agg(["count", "mean", "min", "max"]).round(4)
                          .reset_index().to_dict("records"),
    }

    # =================================================================== (C)
    lib_fps = [fp(s) for s in lib_only]
    lib_fps = [f for f in lib_fps if f is not None]
    lib_sim = np.array([np.sort(np.array(BulkTanimotoSimilarity(f, fps)))[-5:].mean()
                        for f in lib_fps])
    report["library_coverage"] = {
        "n_library_compounds_scored": int(len(lib_sim)),
        "mean_top5_sim_to_training_mean": float(lib_sim.mean()),
        "frac_inside": {f"{t:.1f}": float((lib_sim >= t).mean())
                        for t in (0.3, 0.4, 0.5, 0.6, 0.7)},
    }
    print(f"  library coverage @0.4: "
          f"{report['library_coverage']['frac_inside']['0.4']:.1%}", flush=True)

    # --------------------------------------------------------------- figure 7
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
    ax = axes[0]
    names = [r["bin"].split(" ")[0] for r in bin_rows]
    vals = [r["macro_auroc"] for r in bin_rows]
    ax.bar(names, vals, color=[COLORS[1], COLORS[1], COLORS[0], COLORS[0]],
           edgecolor="black", linewidth=0.6)
    for i, (v, r) in enumerate(zip(vals, bin_rows)):
        ax.text(i, v + 0.008, f"{v:.3f}", ha="center", fontsize=8)
        ax.text(i, 0.02, f"n={r['n_compounds']}", ha="center", fontsize=7,
                color="white")
    ax.axhline(0.5, color="black", lw=0.8, ls=":")
    ax.set_ylim(0, max(vals) + 0.09)
    ax.set_ylabel("macro AUROC")
    ax.set_xlabel("similarity to training fold (quartiles)")
    ax.set_title("(a) accuracy vs applicability domain")

    ax = axes[1]
    ax.hist(ad["mean_top5_sim"], bins=25, range=(0, 1), color=COLORS[0],
            alpha=0.85, label="209 evaluation PFAS", density=True)
    ax.hist(lib_sim, bins=25, range=(0, 1), color=COLORS[4], alpha=0.55,
            label="21k PFASSTRUCT library", density=True)
    ax.set_xlabel("mean Tanimoto to 5 nearest training PFAS")
    ax.set_ylabel("density")
    ax.set_title("(b) domain coverage of the wider PFAS space")
    ax.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig7_applicability.pdf")
    print(f"  wrote {FIG_DIR/'fig7_applicability.pdf'}", flush=True)
    plt.close(fig)

    (OUTPUTS / "applicability_domain.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    ad.to_csv(OUTPUTS / "applicability_domain_per_compound.csv", index=False)

    # --------------------------------------------------------------- markdown
    cs = report["chemical_space"]
    adr = report["applicability_domain"]
    lc = report["library_coverage"]
    md = ["# Chemical space and applicability domain",
          "",
          "Requested by peer review (chemical-space plot with clustering and "
          "PFAS/non-PFAS labelling) and peer review (comment 4, applicability "
          "domain).",
          "",
          "## A. Chemical space",
          "",
          f"- {cs['n_eval_pfas']} evaluation PFAS, {cs['n_library_pfas']} sampled "
          f"PFASSTRUCT library PFAS, {cs['n_non_pfas']} non-PFAS Tox21 compounds",
          f"- nearest-neighbour PFAS/non-PFAS purity in Morgan space: "
          f"**{cs['nearest_neighbour_pfas_vs_nonpfas_purity']:.3f}**",
          "- figure: `paper/figures/fig6_chemspace.pdf`",
          "",
          "## B. Applicability domain of the headline model",
          "",
          f"AD distance = {adr['definition']}.",
          "",
          "| Similarity bin | compounds | range | macro AUROC |",
          "|---|---:|---:|---:|"]
    for r in adr["quartile_bins"]:
        au = r["macro_auroc"]
        md.append(f"| {r['bin']} | {r['n_compounds']} | "
                  f"{r['mean_top5_sim_range'][0]:.2f}-{r['mean_top5_sim_range'][1]:.2f} "
                  f"| {'n/a' if au is None else f'{au:.3f}'} |")
    md += ["", "| Inside-domain threshold | compounds retained | fraction | macro AUROC |",
           "|---|---:|---:|---:|"]
    for r in adr["fixed_thresholds"]:
        au = r["macro_auroc_inside"]
        md.append(f"| mean-top-5 Tanimoto >= {r['threshold_mean_top5_tanimoto']:.1f} "
                  f"| {r['n_compounds_inside']} | {r['frac_inside']:.1%} "
                  f"| {'n/a' if au is None else f'{au:.3f}'} |")
    md += ["",
           "## C. How much of the wider PFAS space is inside the domain?",
           "",
           f"Scored {lc['n_library_compounds_scored']:,} PFASSTRUCT compounds not in "
           f"the evaluation set:",
           "",
           "| Threshold | fraction of library inside |",
           "|---|---:|"]
    for t, v in lc["frac_inside"].items():
        md.append(f"| mean-top-5 Tanimoto >= {t} | {v:.1%} |")
    md += ["", "- figure: `paper/figures/fig7_applicability.pdf`",
           "", "Generated by `plan_b/scripts/37_chemspace_applicability.py`."]
    (OUTPUTS / "APPLICABILITY_DOMAIN.md").write_text("\n".join(md), encoding="utf-8")
    print(f"\nwrote {OUTPUTS/'APPLICABILITY_DOMAIN.md'}")


if __name__ == "__main__":
    main()
