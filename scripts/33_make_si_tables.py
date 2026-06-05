"""Task 33 — generate Supporting Information LaTeX tables from result artifacts.

Emits self-contained longtable .tex files into paper/si/ for the ES&T
Supporting Information document (SI.tex). Every number is read from an existing
artifact (no new model runs) except the Butina-cutoff split sweep, which is a
deterministic CPU reproduction of the splitter.

Outputs (paper/si/):
  tab_s1_per_endpoint.tex   156 ToxCast endpoints: mean AUROC/AUPRC (headline)
  tab_s2_kd_overlap.tex     42 Kd PFAS: in/out-of-distribution split + SMILES
  tab_s3_subfamily_out.tex  per-subfamily in-distribution vs OOD (subfamily-out)
  tab_s4_subfamily_assign.tex  209 PFAS: subfamily + SMILES
  tab_s5_butina_sweep.tex   per-fold sizes at Butina cutoffs 0.5--0.8
  tab_s6_conformal.tex      repeated cross-fold + pooled conformal detail
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.scaffold_split import ButinaKFold  # noqa: E402

OUT = PROJECT / "paper/si"
OUT.mkdir(parents=True, exist_ok=True)
OUTPUTS = PROJECT / "plan_b/outputs"
KD_CSV = PROJECT / "datasets/pfas/published_endpoints/kd_soil_water_xie2024/labels_per_pfas.csv"
LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"


def tex_smiles(s: str) -> str:
    """Escape a SMILES for LaTeX and make it breakable with \\seqsplit."""
    s = s.replace("\\", r"\textbackslash{}").replace("#", r"\#")
    s = s.replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")
    return r"\seqsplit{" + s + "}"


def longtable(caption, label, colspec, header, rows, note=None, small=True):
    sz = r"\footnotesize" if small else ""
    body = "\n".join(rows)
    notetex = (f"\n\\multicolumn{{{header.count('&')+1}}}{{l}}{{\\footnotesize {note}}}\\\\"
               if note else "")
    return f"""{{{sz}
\\begin{{longtable}}{{{colspec}}}
\\caption{{{caption}}}\\label{{{label}}}\\\\
\\toprule
{header}\\\\
\\midrule
\\endfirsthead
\\toprule
{header}\\\\
\\midrule
\\endhead
\\bottomrule
\\endfoot
{body}{notetex}
\\end{{longtable}}
}}
"""


def main():
    df, ep_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT)

    # ---- S1: per-endpoint AUROC/AUPRC (headline molformer_no_da_ft) ----
    au = np.full((5, len(ep_ids)), np.nan)
    ap = np.full((5, len(ep_ids)), np.nan)
    ids = None
    for k in range(5):
        d = json.load(open(OUTPUTS / f"molformer_no_da_ft/fold_{k}.json"))
        au[k] = d["metrics"]["per_endpoint_auroc"]
        ap[k] = d["metrics"]["per_endpoint_auprc"]
        ids = d["endpoint_ids"]
    mean_au = np.nanmean(au, axis=0)
    mean_ap = np.nanmean(ap, axis=0)
    nfold = np.sum(~np.isnan(au), axis=0)
    order = np.argsort(-np.where(np.isnan(mean_au), -1, mean_au))
    rows = []
    for j in order:
        a = "--" if np.isnan(mean_au[j]) else f"{mean_au[j]:.3f}"
        p = "--" if np.isnan(mean_ap[j]) else f"{mean_ap[j]:.3f}"
        eid = ids[j].replace("_", r"\_")
        rows.append(f"{eid} & {a} & {p} & {nfold[j]} \\\\")
    (OUT / "tab_s1_per_endpoint.tex").write_text(longtable(
        "Per-endpoint performance of the off-the-shelf MolFormer multi-task model "
        "(headline) across the 156 ToxCast endpoints: mean AUROC and AUPRC over the "
        "5 Tanimoto-Butina folds, with the number of folds in which the endpoint was "
        "evaluable (a fold is dropped when the test set has fewer than 5 labelled "
        "compounds or is single-class). Sorted by mean AUROC.",
        "tab:si_per_endpoint", "lccc",
        "Endpoint & mean AUROC & mean AUPRC & folds", rows), encoding="utf-8")
    print(f"S1: {len(rows)} endpoints", flush=True)

    # ---- S2: Kd leave-overlap-out split ----
    tox_dtx = set(df["dtxsid"].astype(str)); tox_smi = set(df["smiles"].astype(str))
    kd = pd.read_csv(KD_CSV)
    kd["ov"] = (kd["dtxsid"].astype(str).isin(tox_dtx)
                | kd["smiles"].astype(str).isin(tox_smi))
    kd = kd.sort_values(["ov", "pfas_name"], ascending=[False, True])
    rows = []
    for _, r in kd.iterrows():
        flag = "in-distribution" if r["ov"] else "\\textbf{held-out}"
        rows.append(f"{str(r['pfas_name'])[:22]} & {r['dtxsid']} & {flag} & "
                    f"{tex_smiles(str(r['smiles']))} \\\\")
    (OUT / "tab_s2_kd_overlap.tex").write_text(longtable(
        f"Leave-overlap-out split for the soil-water $K_\\mathrm{{d}}$ transfer test "
        f"({int(kd['ov'].sum())} in-distribution PFAS that share a structure with the "
        f"209 ToxCast PFAS; {int((~kd['ov']).sum())} held-out PFAS whose chemistry is "
        f"unseen there). The model is trained on the in-distribution set and tested on "
        f"the held-out set.",
        "tab:si_kd_overlap", "lll>{\\raggedright\\arraybackslash}p{5.2cm}",
        "PFAS & DTXSID & Split & SMILES", rows), encoding="utf-8")
    print(f"S2: {len(kd)} Kd PFAS ({int(kd['ov'].sum())} in / {int((~kd['ov']).sum())} out)", flush=True)

    # ---- S3: subfamily-out (true OOD) results ----
    so = json.load(open(OUTPUTS / "subfamily_out_cv.json"))
    indist = {  # in-distribution per-subfamily AUROC from script 15 / Table 8
        "PFECA": 0.906, "FTOH": 0.787, "PFCA": 0.777, "PFSA": 0.724,
        "OTHER": 0.690, "UVCB_PROFLUO": 0.710, "FOSA_FOSE": 0.427}
    rows = []
    for r in sorted([x for x in so["rows"] if not x.get("skipped")],
                    key=lambda z: -z["macro_auroc"]):
        fam = r["subfamily"].replace("_", "\\_")
        idd = indist.get(r["subfamily"], float("nan"))
        idds = "--" if idd != idd else f"{idd:.3f}"
        rows.append(f"{fam} & {r['n_test_mols']} & {r['n_endpoints_evaluable']} & "
                    f"{idds} & {r['macro_auroc']:.3f} & {r['macro_auprc']:.3f} \\\\")
    (OUT / "tab_s3_subfamily_out.tex").write_text(longtable(
        "Leave-one-subfamily-out (true OOD) results: each subfamily is held out "
        "entirely and the matched multi-task MolFormer is fine-tuned on the rest. "
        "In-distribution AUROC is the per-subfamily value under generic Butina CV "
        "(main-text Table~8). PFESA ($n=1$) is unevaluable and omitted.",
        "tab:si_subfamily_out", "lccccc",
        "Subfamily & $n$ & eval.\\ endpts & in-dist AUROC & OOD AUROC & OOD AUPRC",
        rows, small=False), encoding="utf-8")
    print(f"S3: {len(rows)} subfamilies", flush=True)

    # ---- S4: per-compound subfamily assignment (209) ----
    sub = pd.read_csv(OUTPUTS / "ood_subfamily_per_mol.csv")
    sub = sub.sort_values(["subfamily", "dtxsid"])
    rows = []
    for _, r in sub.iterrows():
        fam = str(r["subfamily"]).replace("_", r"\_")
        rows.append(f"{r['dtxsid']} & {fam} & {tex_smiles(str(r['smiles']))} \\\\")
    (OUT / "tab_s4_subfamily_assign.tex").write_text(longtable(
        f"PFAS subfamily assignments for the {len(sub)} evaluation compounds "
        f"(rule-based classifier, \\texttt{{pfas\\_b.subfamilies}}). Used for the "
        f"subfamily-out CV (Table~\\ref{{tab:si_subfamily_out}}).",
        "tab:si_subfamily_assign", "ll>{\\raggedright\\arraybackslash}p{6.2cm}",
        "DTXSID & Subfamily & SMILES", rows), encoding="utf-8")
    print(f"S4: {len(sub)} compounds", flush=True)

    # ---- S5: Butina-cutoff split sweep (deterministic reproduction) ----
    smiles = df["smiles"].astype(str).tolist()
    rows = []
    for cut in [0.5, 0.6, 0.7, 0.8]:
        folds = list(ButinaKFold(n_folds=5, seed=42, cutoff=cut).split(smiles))
        sizes = [len(va) for _, va in folds]
        rows.append(f"{cut:.1f} & " + " & ".join(str(s) for s in sizes)
                    + f" & {np.mean(sizes):.1f} \\\\")
    (OUT / "tab_s5_butina_sweep.tex").write_text(longtable(
        "Stability of the 5-fold Tanimoto-Butina partition of the 209 PFAS to the "
        "similarity cutoff: per-fold compound counts at cutoffs 0.5--0.8. The "
        "partition is essentially unchanged across this range, so the reported "
        "splits are not fragile to the exact cutoff.",
        "tab:si_butina", "lccccccc",
        "Cutoff & Fold 1 & Fold 2 & Fold 3 & Fold 4 & Fold 5 & mean",
        rows, small=False), encoding="utf-8")
    print("S5: butina sweep done", flush=True)

    # ---- S6: conformal detail ----
    rep = json.load(open(OUTPUTS / "conformal_repeated.json"))
    pol = json.load(open(OUTPUTS / "conformal_pooled.json"))
    lines = [r"{\footnotesize", r"\begin{table}[htbp]\centering",
             r"\caption{Conformal calibration detail (companion to main-text "
             r"Table~3). Top: repeated true-holdout protocol, per-fold mean marginal "
             r"coverage over 200 splits each. Bottom: pooled-holdout sweep over the "
             r"calibration fraction.}\label{tab:si_conformal}",
             r"\begin{tabular}{lcccccc}", r"\toprule",
             r"\multicolumn{7}{l}{\textit{Repeated true-holdout (per-fold marginal coverage, 200 splits/fold)}}\\",
             r"\midrule",
             "Fold & 1 & 2 & 3 & 4 & 5 & overall \\\\", r"\midrule"]
    pf = rep["per_fold_marginal"]
    lines.append("Marginal & " + " & ".join(f"{v:.3f}" for v in pf)
                 + f" & {rep['marginal_mean']:.3f} \\\\")
    lines += [r"\midrule",
              r"\multicolumn{7}{l}{\textit{Pooled-holdout sweep (calibration fraction)}}\\",
              r"\midrule",
              "Cal.\\ frac & n\\_cal & marginal & pos-class & neg-class & fallback\\% & singleton\\% \\\\",
              r"\midrule"]
    for fr in ["0.5", "0.6", "0.7"]:
        s = pol["sweep"][fr]
        lines.append(f"{fr} & {s['n_cal_rows']} & {s['marginal_mean']:.3f} & "
                     f"{s['cov_pos_mean']:.3f} & {s['cov_neg_mean']:.3f} & "
                     f"{s['fallback_frac_mean']*100:.0f} & "
                     f"{s['frac_singleton_mean']*100:.0f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}", "}"]
    (OUT / "tab_s6_conformal.tex").write_text("\n".join(lines), encoding="utf-8")
    print("S6: conformal detail done", flush=True)

    print("\nall SI tables written to", OUT)


if __name__ == "__main__":
    main()
