"""Task 42 — supply detail on the 156
ToxCast endpoints themselves, not only their per-endpoint scores.

Emits two SI artifacts:
  tab_s12_endpoint_catalogue.tex  one row per endpoint: assay name, intended
                                  target family, assay function type, detection
                                  technology, organism, PFAS tested, actives,
                                  active rate
  tab_s13_endpoint_families.tex   a compact roll-up by intended target family

Everything is read from the invitroDB v4.3 parquets already extracted by
script 02 and from the per-endpoint label files; nothing is refit.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402

INVITRODB = PROJECT / "plan_b/data_cache/invitrodb"
LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUT = PROJECT / "paper/si"


def tex(s) -> str:
    s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    for a, b in (("\\", ""), ("&", r"\&"), ("_", r"\_"), ("%", r"\%"),
                 ("#", r"\#"), ("$", r"\$")):
        s = s.replace(a, b)
    return s


def longtable(caption, label, colspec, header, rows, note=None, small=True):
    sz = r"\scriptsize" if small else ""
    ncol = header.count("&") + 1
    notetex = (f"\n\\multicolumn{{{ncol}}}{{p{{0.95\\textwidth}}}}"
               f"{{\\footnotesize {note}}}\\\\" if note else "")
    return (f"{{{sz}\n\\begin{{longtable}}{{{colspec}}}\n"
            f"\\caption{{{caption}}}\\label{{{label}}}\\\\\n"
            f"\\toprule\n{header}\\\\\n\\midrule\n\\endfirsthead\n"
            f"\\toprule\n{header}\\\\\n\\midrule\n\\endhead\n"
            f"\\bottomrule{notetex}\n\\endfoot\n"
            + "\n".join(rows) + "\n\\end{longtable}\n}\n")


def main() -> None:
    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT,
                                             endpoint_filter="aeid_")
    Y = df[endpoint_ids].to_numpy(dtype=float)
    M = Y >= 0
    n_tested = M.sum(axis=0)
    n_active = ((Y == 1) & M).sum(axis=0)

    ace = pd.read_parquet(INVITRODB / "assay_component_endpoint.parquet")
    ac = pd.read_parquet(INVITRODB / "assay_component.parquet")
    a = pd.read_parquet(INVITRODB / "assay.parquet")
    meta = (ace.merge(ac[["acid", "aid", "detection_technology_type"]], on="acid",
                      how="left")
              .merge(a[["aid", "organism", "tissue"]], on="aid", how="left"))
    meta["aeid"] = meta["aeid"].astype(str)
    lut = meta.set_index("aeid").to_dict("index")

    rows, fam_rows = [], []
    recs = []
    for j, eid in enumerate(endpoint_ids):
        key = eid.replace("aeid_", "")
        m = lut.get(key, {})
        rec = {
            "aeid": key,
            "name": m.get("assay_component_endpoint_name", ""),
            "family": m.get("intended_target_family", "") or "unspecified",
            "function": m.get("assay_function_type", "") or "unspecified",
            "tech": m.get("detection_technology_type", "") or "unspecified",
            "organism": m.get("organism", "") or "unspecified",
            "n_tested": int(n_tested[j]),
            "n_active": int(n_active[j]),
        }
        rec["active_rate"] = rec["n_active"] / max(rec["n_tested"], 1)
        recs.append(rec)
        rows.append(
            f"{rec['aeid']} & {tex(rec['name'])} & {tex(rec['family'])} & "
            f"{tex(rec['function'])} & {tex(rec['tech'])} & {rec['n_tested']} & "
            f"{rec['n_active']} & {rec['active_rate']:.3f} \\\\")

    cat = pd.DataFrame(recs)
    cat.to_csv(PROJECT / "plan_b/outputs/endpoint_catalogue.csv", index=False)

    (OUT / "tab_s12_endpoint_catalogue.tex").write_text(longtable(
        f"Catalogue of the {len(endpoint_ids)} ToxCast endpoints used in this "
        "study. ``PFAS tested'' and ``actives'' are counts over the 209-compound "
        "evaluation union; endpoints were selected by requiring at least 100 "
        "PFAS tested and at least 10 actives. Assay metadata are from invitroDB "
        "v4.3.",
        "tab:si_endpoint_catalogue",
        "llp{2.3cm}p{1.7cm}p{2.3cm}ccc",
        "aeid & Assay endpoint & Target family & Function & Detection & PFAS "
        "tested & Actives & Active rate",
        rows), encoding="utf-8")
    print(f"S12: {len(rows)} endpoints", flush=True)

    g = (cat.groupby("family")
            .agg(n_endpoints=("aeid", "size"),
                 median_tested=("n_tested", "median"),
                 median_actives=("n_active", "median"),
                 mean_active_rate=("active_rate", "mean"))
            .sort_values("n_endpoints", ascending=False).reset_index())
    for _, r in g.iterrows():
        fam_rows.append(f"{tex(r['family'])} & {int(r['n_endpoints'])} & "
                        f"{r['median_tested']:.0f} & {r['median_actives']:.0f} & "
                        f"{r['mean_active_rate']:.3f} \\\\")
    fam_rows.append(r"\midrule")
    fam_rows.append(f"\\emph{{All endpoints}} & {len(cat)} & "
                    f"{cat['n_tested'].median():.0f} & "
                    f"{cat['n_active'].median():.0f} & "
                    f"{cat['active_rate'].mean():.3f} \\\\")
    (OUT / "tab_s13_endpoint_families.tex").write_text(longtable(
        "The 156 endpoints rolled up by intended target family (invitroDB v4.3). "
        "Counts are over the 209-compound evaluation union.",
        "tab:si_endpoint_families", "lcccc",
        "Intended target family & endpoints & median PFAS tested & median "
        "actives & mean active rate",
        fam_rows, small=False), encoding="utf-8")
    print(f"S13: {len(g)} target families", flush=True)
    print(g.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
