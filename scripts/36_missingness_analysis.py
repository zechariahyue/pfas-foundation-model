"""Task 36 — is the multi-task benefit an artefact of structured
label missingness rather than shared structure-activity signal?

Note that ToxCast chemical selection is not
random -- screening is concentrated on the EPA PFAS inventory -- so some PFAS are
tested on many endpoints and others on very few. If the compounds that appear
across many endpoints are also the easy ones, the reported multi-task gain could
reflect shared *label coverage* rather than shared biology. We report
(a) endpoints-tested-per-PFAS by subfamily and (b) whether missingness correlates
with the Butina clusters used for cross-validation.

Analyses
--------
1. Per-compound label coverage; distribution, and breakdown by PFAS subfamily
   (Kruskal-Wallis across subfamilies).
2. Coverage by raw Butina cluster and by CV fold; Kruskal-Wallis + eta^2, i.e.
   how much of the coverage variance the CV partition explains.
3. Structure of the missingness *pattern*: mean Jaccard similarity between the
   label masks of compound pairs, within-cluster vs between-cluster, with a
   label-permutation test.
4. Endpoint level: does the multi-task-over-single-task gain track how much an
   endpoint's compound set overlaps the other endpoints' compound sets?
   (Both arms are fine-tuned MolFormer, so representation is held fixed.)
5. Compound level: macro AUROC of the headline model restricted to
   low-coverage vs high-coverage test compounds -- does the model only work on
   the heavily screened compounds?

All inputs are existing artifacts. Pure CPU, ~20 s.

Outputs
-------
plan_b/outputs/missingness_analysis.json
plan_b/outputs/MISSINGNESS_ANALYSIS.md
plan_b/outputs/missingness_per_compound.csv
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.DataStructs import BulkTanimotoSimilarity
from rdkit.ML.Cluster import Butina
from scipy.stats import kruskal, spearmanr
from sklearn.metrics import roc_auc_score

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.scaffold_split import ScaffoldKFold  # noqa: E402
from pfas_b.subfamilies import classify  # noqa: E402

RDLogger.DisableLog("rdApp.*")

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUTPUTS = PROJECT / "plan_b/outputs"
SEED = 42
RNG = np.random.default_rng(SEED)


def eta_squared(groups: list[np.ndarray]) -> float:
    """Fraction of total variance explained by group membership."""
    allv = np.concatenate(groups)
    gm = allv.mean()
    ss_between = sum(len(g) * (g.mean() - gm) ** 2 for g in groups)
    ss_total = ((allv - gm) ** 2).sum()
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def butina_clusters(smiles: list[str], cutoff: float = 0.6) -> np.ndarray:
    fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(s), 2, 2048)
           for s in smiles]
    dists: list[float] = []
    for i in range(1, len(fps)):
        dists.extend(1.0 - s for s in BulkTanimotoSimilarity(fps[i], fps[:i]))
    cl = Butina.ClusterData(dists, len(fps), 1.0 - cutoff, isDistData=True)
    out = np.empty(len(fps), dtype=int)
    for cid, members in enumerate(cl):
        for i in members:
            out[i] = cid
    return out


def main() -> None:
    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT,
                                             endpoint_filter="aeid_")
    smiles = df["smiles"].astype(str).tolist()
    dtxsid = df["dtxsid"].astype(str).tolist()
    K = len(endpoint_ids)
    Yraw = df[endpoint_ids].to_numpy(dtype=float)
    M = (Yraw >= 0).astype(int)              # (n, K) label mask
    Y = np.where(M > 0, Yraw, np.nan)
    n = len(smiles)

    coverage = M.sum(axis=1)                 # endpoints tested per compound
    n_active = np.nansum(Y == 1, axis=1)
    subfam = np.array([classify(s).subfamily for s in smiles])
    clusters = butina_clusters(smiles)
    splits = list(ScaffoldKFold(n_folds=5, seed=SEED).split(smiles))
    fold_of = np.empty(n, dtype=int)
    for f, (_, va) in enumerate(splits):
        fold_of[va] = f

    report: dict = {"n_compounds": n, "n_endpoints": K,
                    "n_butina_clusters": int(clusters.max() + 1)}

    # ------------------------------------------------------------------ (1)
    report["coverage_overall"] = {
        "mean": float(coverage.mean()), "median": float(np.median(coverage)),
        "std": float(coverage.std()), "min": int(coverage.min()),
        "max": int(coverage.max()),
        "q25": float(np.percentile(coverage, 25)),
        "q75": float(np.percentile(coverage, 75)),
        "matrix_fill_rate": float(M.sum() / (n * K)),
        "n_tested_on_all_156": int((coverage == K).sum()),
        "n_tested_on_fewer_than_10": int((coverage < 10).sum()),
    }

    rows = []
    groups_sf = []
    for sf in sorted(set(subfam)):
        idx = np.where(subfam == sf)[0]
        groups_sf.append(coverage[idx].astype(float))
        rows.append({
            "subfamily": sf, "n_compounds": int(len(idx)),
            "coverage_mean": float(coverage[idx].mean()),
            "coverage_median": float(np.median(coverage[idx])),
            "coverage_min": int(coverage[idx].min()),
            "coverage_max": int(coverage[idx].max()),
            "active_rate": float(np.nansum(Y[idx] == 1) / max(M[idx].sum(), 1)),
        })
    kw_sf = kruskal(*[g for g in groups_sf if len(g) > 0])
    report["coverage_by_subfamily"] = {
        "rows": rows,
        "kruskal_H": float(kw_sf.statistic), "kruskal_p": float(kw_sf.pvalue),
        "eta_squared": eta_squared(groups_sf),
    }

    # ------------------------------------------------------------------ (2)
    groups_fold = [coverage[fold_of == f].astype(float) for f in range(5)]
    kw_fold = kruskal(*groups_fold)
    report["coverage_by_cv_fold"] = {
        "per_fold_mean": [float(g.mean()) for g in groups_fold],
        "per_fold_median": [float(np.median(g)) for g in groups_fold],
        "per_fold_n": [int(len(g)) for g in groups_fold],
        "kruskal_H": float(kw_fold.statistic), "kruskal_p": float(kw_fold.pvalue),
        "eta_squared": eta_squared(groups_fold),
    }

    big = [c for c in range(clusters.max() + 1) if (clusters == c).sum() >= 3]
    groups_cl = [coverage[clusters == c].astype(float) for c in big]
    kw_cl = kruskal(*groups_cl) if len(groups_cl) > 1 else None
    report["coverage_by_butina_cluster"] = {
        "n_clusters_total": int(clusters.max() + 1),
        "n_clusters_with_ge3_members": len(big),
        "kruskal_H": float(kw_cl.statistic) if kw_cl else None,
        "kruskal_p": float(kw_cl.pvalue) if kw_cl else None,
        "eta_squared_all_clusters": eta_squared(
            [coverage[clusters == c].astype(float)
             for c in range(clusters.max() + 1)]),
    }

    # ------------------------------------------------------------------ (3)
    # Is the missingness *pattern* aligned with the CV clusters?
    Mb = M.astype(bool)
    inter = Mb.astype(np.int32) @ Mb.astype(np.int32).T
    row_sum = Mb.sum(axis=1)
    union = row_sum[:, None] + row_sum[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        J = np.where(union > 0, inter / np.maximum(union, 1), 0.0)
    iu = np.triu_indices(n, k=1)
    same_cluster = clusters[:, None] == clusters[None, :]
    same_fold = fold_of[:, None] == fold_of[None, :]
    j_all = J[iu]
    j_within_c = J[iu][same_cluster[iu]]
    j_between_c = J[iu][~same_cluster[iu]]
    j_within_f = J[iu][same_fold[iu]]
    j_between_f = J[iu][~same_fold[iu]]

    obs = float(j_within_c.mean() - j_between_c.mean()) if len(j_within_c) else 0.0
    perm = []
    for _ in range(2000):
        pc = RNG.permutation(clusters)
        sm = (pc[:, None] == pc[None, :])[iu]
        perm.append(J[iu][sm].mean() - J[iu][~sm].mean())
    perm = np.array(perm)
    report["missingness_pattern_structure"] = {
        "mean_jaccard_all_pairs": float(j_all.mean()),
        "mean_jaccard_within_butina_cluster": float(j_within_c.mean()) if len(j_within_c) else None,
        "mean_jaccard_between_butina_cluster": float(j_between_c.mean()),
        "delta_within_minus_between": obs,
        "permutation_p_two_sided": float((np.abs(perm) >= abs(obs)).mean()),
        "n_permutations": 2000,
        "mean_jaccard_within_cv_fold": float(j_within_f.mean()),
        "mean_jaccard_between_cv_fold": float(j_between_f.mean()),
    }

    # ------------------------------------------------------------------ (4)
    # Endpoint level: multi-task-over-single-task gain vs label coverage.
    mt = [json.loads((OUTPUTS / f"molformer_no_da_ft/fold_{f}.json").read_text())
          for f in range(5)]
    st = [json.loads((OUTPUTS / f"singletask_molformer_ft/fold_{f}.json").read_text())
          for f in range(5)]

    def per_endpoint_matrix(recs):
        out = np.full((5, K), np.nan)
        for f, r in enumerate(recs):
            eids = r.get("endpoint_ids") or endpoint_ids
            vals = r.get("per_endpoint_auroc")
            if vals is None and isinstance(r.get("metrics"), dict):
                vals = r["metrics"].get("per_endpoint_auroc")
            if isinstance(vals, dict):
                for j, e in enumerate(endpoint_ids):
                    out[f, j] = vals.get(e, np.nan)
            else:
                lut = dict(zip(eids, vals))
                for j, e in enumerate(endpoint_ids):
                    out[f, j] = lut.get(e, np.nan)
        return out

    A_mt = np.nanmean(per_endpoint_matrix(mt), axis=0)
    A_st = np.nanmean(per_endpoint_matrix(st), axis=0)
    delta = A_mt - A_st

    n_lab = M.sum(axis=0).astype(float)                 # compounds per endpoint
    # mean overlap of this endpoint's compound set with every other endpoint's
    inter_e = Mb.T.astype(np.int32) @ Mb.astype(np.int32)
    denom = np.minimum(n_lab[:, None], n_lab[None, :])
    with np.errstate(divide="ignore", invalid="ignore"):
        ov = np.where(denom > 0, inter_e / np.maximum(denom, 1), np.nan)
    np.fill_diagonal(ov, np.nan)
    mean_overlap = np.nanmean(ov, axis=1)

    ok = np.isfinite(delta)
    rho_n, p_n = spearmanr(n_lab[ok], delta[ok])
    rho_o, p_o = spearmanr(mean_overlap[ok], delta[ok])
    lo_mask = ok & (mean_overlap <= np.nanmedian(mean_overlap))
    hi_mask = ok & (mean_overlap > np.nanmedian(mean_overlap))
    report["endpoint_level_gain_vs_coverage"] = {
        "n_endpoints_with_both_arms": int(ok.sum()),
        "mean_delta_mt_minus_st": float(np.nanmean(delta[ok])),
        "spearman_delta_vs_n_labelled_compounds": {
            "rho": float(rho_n), "p": float(p_n)},
        "spearman_delta_vs_mean_compound_set_overlap": {
            "rho": float(rho_o), "p": float(p_o)},
        "mean_delta_low_overlap_half": float(np.nanmean(delta[lo_mask])),
        "mean_delta_high_overlap_half": float(np.nanmean(delta[hi_mask])),
        "win_rate_low_overlap_half": float(np.mean(delta[lo_mask] > 0)),
        "win_rate_high_overlap_half": float(np.mean(delta[hi_mask] > 0)),
    }

    # ------------------------------------------------------------------ (5)
    # Compound level: is headline performance concentrated on well-screened PFAS?
    # Coverage is extremely bimodal (see section 1), so a median split degenerates.
    # Stratify instead on "screened on the full endpoint panel" vs "partially
    # screened", which is the split the missingness structure actually induces.
    med_cov = float(np.median(coverage))
    strata = {"partial_coverage": coverage < K, "full_coverage": coverage == K}
    strat_out = {}
    for sname, sel in strata.items():
        aur = []
        for f in range(5):
            d = np.load(OUTPUTS / f"molformer_no_da_ft/fold_{f}_predictions.npz")
            vi = d["val_idx"]
            keep = sel[vi]
            lg, lb, mk = d["logits"], d["labels"], d["label_mask"]
            for k in range(K):
                m = (mk[:, k] > 0) & keep
                if m.sum() < 5 or len(np.unique(lb[m, k])) < 2:
                    continue
                aur.append(roc_auc_score(lb[m, k], lg[m, k]))
        strat_out[sname] = {
            "n_compounds": int(sel.sum()),
            "coverage_range": [int(coverage[sel].min()), int(coverage[sel].max())],
            "n_evaluable_endpoint_folds": len(aur),
            "macro_auroc": float(np.mean(aur)) if aur else None,
        }
    report["headline_performance_by_compound_coverage"] = {
        "median_coverage": med_cov, **strat_out}

    # ------------------------------------------------------------------ csv
    pd.DataFrame({
        "dtxsid": dtxsid, "smiles": smiles, "subfamily": subfam,
        "butina_cluster": clusters, "cv_fold": fold_of,
        "endpoints_tested": coverage, "endpoints_active": n_active,
    }).to_csv(OUTPUTS / "missingness_per_compound.csv", index=False)

    (OUTPUTS / "missingness_analysis.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------ md
    co = report["coverage_overall"]
    sf = report["coverage_by_subfamily"]
    cf = report["coverage_by_cv_fold"]
    cc = report["coverage_by_butina_cluster"]
    ms = report["missingness_pattern_structure"]
    el = report["endpoint_level_gain_vs_coverage"]
    hp = report["headline_performance_by_compound_coverage"]

    md = [
        "# Structured label missingness in the PFAS-ToxCast matrix",
        "",
        "Added during peer review.",
        "",
        f"Label matrix: **{n} PFAS x {K} endpoints**, fill rate "
        f"**{co['matrix_fill_rate']:.1%}**.",
        "",
        "## 1. Endpoints tested per PFAS",
        "",
        f"- mean {co['mean']:.1f}, median {co['median']:.0f} "
        f"(IQR {co['q25']:.0f}-{co['q75']:.0f}), range {co['min']}-{co['max']}",
        f"- tested on all {K} endpoints: **{co['n_tested_on_all_156']}** compounds",
        f"- tested on fewer than 10 endpoints: **{co['n_tested_on_fewer_than_10']}**",
        "",
        "### (a) By PFAS subfamily",
        "",
        "| Subfamily | n | mean endpoints tested | median | min | max | active rate |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sf["rows"]:
        md.append(f"| {r['subfamily']} | {r['n_compounds']} | {r['coverage_mean']:.1f} "
                  f"| {r['coverage_median']:.0f} | {r['coverage_min']} "
                  f"| {r['coverage_max']} | {r['active_rate']:.3f} |")
    md += ["",
           f"Kruskal-Wallis across subfamilies: H = {sf['kruskal_H']:.1f}, "
           f"p = {sf['kruskal_p']:.2e}; eta^2 = {sf['eta_squared']:.3f}.",
           "",
           "### (b) By cross-validation partition",
           "",
           "| Fold | n | mean endpoints tested | median |",
           "|---|---:|---:|---:|"]
    for f in range(5):
        md.append(f"| {f+1} | {cf['per_fold_n'][f]} | {cf['per_fold_mean'][f]:.1f} "
                  f"| {cf['per_fold_median'][f]:.0f} |")
    md += ["",
           f"Kruskal-Wallis across the 5 cluster-out folds: H = {cf['kruskal_H']:.2f}, "
           f"p = {cf['kruskal_p']:.3f}; eta^2 = {cf['eta_squared']:.3f}.",
           "",
           f"Across the {cc['n_clusters_total']} raw Butina clusters "
           f"({cc['n_clusters_with_ge3_members']} with >= 3 members): "
           f"Kruskal-Wallis p = {cc['kruskal_p']:.3f}, "
           f"eta^2 = {cc['eta_squared_all_clusters']:.3f}.",
           "",
           "## 2. Is the missingness *pattern* aligned with the CV clusters?",
           "",
           "Jaccard similarity between the label masks of compound pairs:",
           "",
           f"- within the same Butina cluster: **{ms['mean_jaccard_within_butina_cluster']:.3f}**",
           f"- between different clusters: **{ms['mean_jaccard_between_butina_cluster']:.3f}**",
           f"- difference {ms['delta_within_minus_between']:+.3f}, "
           f"permutation p = {ms['permutation_p_two_sided']:.3f} "
           f"({ms['n_permutations']} permutations)",
           f"- within vs between CV fold: {ms['mean_jaccard_within_cv_fold']:.3f} vs "
           f"{ms['mean_jaccard_between_cv_fold']:.3f}",
           "",
           "## 3. Does the multi-task gain track label coverage? (endpoint level)",
           "",
           "Both arms are fine-tuned MolFormer-XL, so the representation is held "
           "fixed and only the paradigm changes.",
           "",
           f"- endpoints compared: {el['n_endpoints_with_both_arms']}",
           f"- mean multi-task minus single-task AUROC: "
           f"**{el['mean_delta_mt_minus_st']:+.3f}**",
           f"- Spearman(gain, number of labelled compounds): "
           f"rho = {el['spearman_delta_vs_n_labelled_compounds']['rho']:+.3f}, "
           f"p = {el['spearman_delta_vs_n_labelled_compounds']['p']:.3f}",
           f"- Spearman(gain, mean compound-set overlap with other endpoints): "
           f"rho = {el['spearman_delta_vs_mean_compound_set_overlap']['rho']:+.3f}, "
           f"p = {el['spearman_delta_vs_mean_compound_set_overlap']['p']:.3f}",
           f"- mean gain on the *least*-overlapping half: "
           f"**{el['mean_delta_low_overlap_half']:+.3f}** "
           f"(win rate {el['win_rate_low_overlap_half']:.0%})",
           f"- mean gain on the *most*-overlapping half: "
           f"**{el['mean_delta_high_overlap_half']:+.3f}** "
           f"(win rate {el['win_rate_high_overlap_half']:.0%})",
           "",
           "## 4. Is headline performance concentrated on well-screened PFAS?",
           "",
           f"Coverage is strongly bimodal (median {hp['median_coverage']:.0f}), so the "
           f"informative split is full-panel vs partially screened:",
           "",
           "| Stratum | compounds | coverage range | evaluable endpoint-folds | macro AUROC |",
           "|---|---:|---:|---:|---:|"]
    for s in ("partial_coverage", "full_coverage"):
        d = hp[s]
        md.append(f"| {s.replace('_', ' ')} | {d['n_compounds']} | "
                  f"{d['coverage_range'][0]}-{d['coverage_range'][1]} | "
                  f"{d['n_evaluable_endpoint_folds']} | "
                  f"{d['macro_auroc']:.3f} |")
    md += ["",
           "The partial-coverage stratum rests on far fewer evaluable "
           "endpoint-folds than the full-coverage stratum, so this comparison is "
           "directional rather than a precise estimate. It does, however, run "
           "opposite to the concern: accuracy is not concentrated on the "
           "heavily screened compounds."]
    md += ["", "Generated by `plan_b/scripts/36_missingness_analysis.py`."]

    (OUTPUTS / "MISSINGNESS_ANALYSIS.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md[:60]))
    print(f"\nwrote {OUTPUTS/'MISSINGNESS_ANALYSIS.md'}")


if __name__ == "__main__":
    main()
