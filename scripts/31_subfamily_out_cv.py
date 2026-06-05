"""Task 31 — subfamily-out cross-validation (the proper OOD test).

Script 15 reported per-subfamily accuracy under *generic* Butina folds, where
a held-out subfamily still had members in the training fold — so it measured
in-distribution per-subfamily performance, NOT extrapolation. It explicitly
deferred a true subfamily-out CV.

This is that test. For each PFAS subfamily (rule-based classifier in
pfas_b.subfamilies), we hold the ENTIRE subfamily out, fine-tune the matched
multi-task MolFormer on all other subfamilies (headline recipe: 50 epochs,
5-epoch head warmup, LR 3e-5, batch 16, bf16), and evaluate on the held-out
subfamily. This forces genuine chemistry extrapolation.

Compare the resulting macro AUROC against the in-distribution Butina-CV
per-subfamily numbers (script 15 / ood_subfamily_summary.md) to quantify the
OOD penalty.

Run:  python d:/PFas/plan_b/scripts/31_subfamily_out_cv.py
Output: outputs/subfamily_out_cv.md + .json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.multitask import load_multitask_labels  # noqa: E402
from pfas_b.subfamilies import classify  # noqa: E402

# Reuse script 26's matched FTMulti + finetune (+ its cuSOLVER QR fix).
_spec = importlib.util.spec_from_file_location(
    "mn26", PROJECT / "plan_b/scripts/26_moleculenet_2x2.py")
mn26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mn26)

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
PFASSTRUCT = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUT_MD = PROJECT / "plan_b/outputs/subfamily_out_cv.md"
OUT_JSON = PROJECT / "plan_b/outputs/subfamily_out_cv.json"

MAX_LEN = 202
EPOCHS = 50
FREEZE_FIRST = 5
SEED = 42
MIN_TEST_MOLS = 5          # skip subfamilies too small to evaluate
DEVICE = mn26.DEVICE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="ibm/MoLFormer-XL-both-10pct")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--freeze-first", type=int, default=FREEZE_FIRST)
    args = ap.parse_args()

    df, endpoint_ids = load_multitask_labels(LABELS_DIR, PFASSTRUCT)
    smiles = df["smiles"].astype(str).tolist()
    Y = df[endpoint_ids].to_numpy().astype(np.float32)   # -1 = unlabelled
    mask = (Y >= 0).astype(np.float32)
    Yb = np.where(mask > 0, Y, 0.0).astype(np.float32)
    K = len(endpoint_ids)
    fams = np.array([classify(s).subfamily for s in smiles])
    print(f"{len(smiles)} PFAS x {K} endpoints  backbone={args.backbone}", flush=True)
    uniq, counts = np.unique(fams, return_counts=True)
    print("subfamily sizes:", dict(zip(uniq.tolist(), counts.tolist())), flush=True)

    tok = AutoTokenizer.from_pretrained(args.backbone, trust_remote_code=True)
    enc = tok(smiles, truncation=True, padding="max_length",
              max_length=MAX_LEN, return_tensors="pt")
    all_ids = enc["input_ids"].to(DEVICE)
    all_am = enc["attention_mask"].to(DEVICE)
    backbone = AutoModel.from_pretrained(args.backbone, trust_remote_code=True).to(DEVICE)
    pristine = {k: v.detach().clone() for k, v in backbone.state_dict().items()}

    all_idx = np.arange(len(smiles))
    rows = []
    for fam in sorted(uniq.tolist()):
        te = all_idx[fams == fam]
        tr = all_idx[fams != fam]
        if len(te) < MIN_TEST_MOLS:
            print(f"  [{fam}] only {len(te)} mols — skipped", flush=True)
            rows.append({"subfamily": fam, "n_test_mols": int(len(te)),
                         "skipped": True})
            continue
        t0 = time.time()
        backbone.load_state_dict(pristine)
        model = mn26.FTMulti(backbone, K).to(DEVICE)
        sc = mn26.finetune(model, all_ids[tr], all_am[tr], Yb[tr],
                           all_ids[te], all_am[te], args.epochs,
                           args.freeze_first, SEED, multitask=True, M_tr=mask[tr])
        a, ap_ = mn26.macro(Yb[te], sc, mask[te])
        # count evaluable endpoints in the held-out subfamily
        n_ev = 0
        for k in range(K):
            mk = mask[te, k] > 0
            if mk.sum() >= 5 and len(np.unique(Yb[te, k][mk])) >= 2:
                n_ev += 1
        rows.append({"subfamily": fam, "n_test_mols": int(len(te)),
                     "n_endpoints_evaluable": n_ev,
                     "macro_auroc": float(a), "macro_auprc": float(ap_),
                     "skipped": False})
        print(f"  [{fam}] n={len(te)} eval_ep={n_ev} "
              f"macro_auroc={a:.4f} macro_auprc={ap_:.4f} "
              f"({(time.time()-t0)/60:.1f} min)", flush=True)

    evald = [r for r in rows if not r.get("skipped")]
    macro_mean = float(np.nanmean([r["macro_auroc"] for r in evald])) if evald else float("nan")
    summary = {"backbone": args.backbone, "epochs": args.epochs,
               "freeze_first": args.freeze_first,
               "mean_held_out_subfamily_auroc": macro_mean,
               "rows": rows}
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# Subfamily-out CV — true OOD extrapolation\n\n")
        f.write(f"Leave-one-subfamily-out: each PFAS subfamily is held out "
                f"entirely, the matched multi-task MolFormer ({args.backbone}) "
                f"is fine-tuned on all other subfamilies (headline recipe: "
                f"{args.epochs} epochs / {args.freeze_first}-epoch head warmup), "
                f"and evaluated on the held-out subfamily. This is the genuine "
                f"chemistry-extrapolation test that script 15 deferred.\n\n")
        f.write("| Held-out subfamily | n test mols | evaluable endpoints | "
                "macro AUROC (OOD) | macro AUPRC (OOD) |\n")
        f.write("|---|---:|---:|---:|---:|\n")
        for r in rows:
            if r.get("skipped"):
                f.write(f"| {r['subfamily']} | {r['n_test_mols']} | — | "
                        f"(too few mols) | — |\n")
            else:
                f.write(f"| {r['subfamily']} | {r['n_test_mols']} | "
                        f"{r['n_endpoints_evaluable']} | {r['macro_auroc']:.3f} | "
                        f"{r['macro_auprc']:.3f} |\n")
        f.write(f"\nMean held-out-subfamily macro AUROC: **{macro_mean:.3f}** "
                f"(vs ~0.76 in-distribution headline; the gap is the OOD "
                f"extrapolation penalty). Compare per-subfamily against the "
                f"in-distribution Butina-CV numbers in "
                f"`outputs/ood_subfamily_summary.md` (script 15).\n")
    print(f"\nmean held-out-subfamily AUROC: {macro_mean:.4f}")
    print(f"wrote {OUT_MD}\nwrote {OUT_JSON}")


if __name__ == "__main__":
    main()
