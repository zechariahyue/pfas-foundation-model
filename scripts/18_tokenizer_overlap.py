"""W6 fix — measure how much of MolFormer's tokenizer vocabulary is
exercised by PFASSTRUCT, and whether any PFAS-specific tokens are
out-of-vocabulary (UNK).

If essentially all PFAS atoms / functional groups map to in-vocab
tokens, that supports the "MolFormer already saw this chemistry"
explanation for why Stage-1 DA doesn't help.
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer

PROJECT = Path(r"d:/PFas")
PFAS_CSV = PROJECT / "datasets/pfas/comptox_pfasstruct/PFASSTRUCT_v6_2026-05-09.csv"
OUT_MD = PROJECT / "plan_b/outputs/tokenizer_overlap.md"


def main():
    tok = AutoTokenizer.from_pretrained(
        "ibm/MoLFormer-XL-both-10pct", trust_remote_code=True
    )
    vocab = tok.get_vocab()
    print(f"MolFormer vocab size: {len(vocab):,}")
    unk_id = tok.unk_token_id

    df = pd.read_csv(PFAS_CSV, low_memory=False)
    df.columns = [c.replace("﻿", "") for c in df.columns]
    df = df.dropna(subset=["SMILES"])

    print(f"PFASSTRUCT rows: {len(df):,}", flush=True)

    token_counts: Counter = Counter()
    n_unk = 0
    n_total_tokens = 0
    for smi in df["SMILES"]:
        ids = tok(str(smi), add_special_tokens=False)["input_ids"]
        n_total_tokens += len(ids)
        n_unk += sum(1 for i in ids if i == unk_id)
        for i in ids:
            token_counts[i] += 1
    print(f"total tokens emitted: {n_total_tokens:,}", flush=True)
    print(f"UNK tokens emitted:   {n_unk:,}  "
          f"({100*n_unk/max(n_total_tokens,1):.4f}%)", flush=True)
    print(f"unique PFAS tokens used: {len(token_counts):,}  "
          f"(of {len(vocab):,} vocab = "
          f"{100*len(token_counts)/len(vocab):.2f}%)", flush=True)

    # Top 30 most-frequent tokens in PFAS
    id_to_tok = {v: k for k, v in vocab.items()}
    top = token_counts.most_common(30)
    print("\nTop 30 PFAS tokens by frequency:")
    for tid, cnt in top:
        tok_str = id_to_tok.get(tid, "?")
        print(f"  {cnt:>7,}   id={tid:>5}   {tok_str!r}")

    # Tokens that appear in PFAS but are rare in chemistry generally?
    # We can't easily measure global frequency without a reference corpus,
    # but we can flag any token that appears in fewer than e.g. 100 PFAS.
    rare_tokens = [(id_to_tok.get(tid, "?"), cnt)
                   for tid, cnt in token_counts.items() if cnt < 5]
    print(f"\nTokens used in fewer than 5 PFAS: {len(rare_tokens)}")
    if rare_tokens:
        print("Examples:")
        for t, c in sorted(rare_tokens, key=lambda x: x[1])[:10]:
            print(f"  {c:>3}  {t!r}")

    with OUT_MD.open("w", encoding="utf-8") as f:
        f.write("# W6 fix — MolFormer tokenizer vs PFAS vocabulary overlap\n\n")
        f.write(f"Goal: support or refute the hypothesis that MolFormer's "
                f"1.1B-SMILES pretraining already covers PFAS chemistry "
                f"adequately, explaining the negative Stage-1 DA result.\n\n")
        f.write(f"## Headline\n\n")
        f.write(f"- MolFormer vocab size: **{len(vocab):,}**\n")
        f.write(f"- PFASSTRUCT total tokens emitted: **{n_total_tokens:,}**\n")
        f.write(f"- UNK tokens emitted: **{n_unk:,}** "
                f"({100*n_unk/max(n_total_tokens,1):.4f}%)\n")
        f.write(f"- Unique tokens used on PFAS: **{len(token_counts):,}** "
                f"({100*len(token_counts)/len(vocab):.2f}% of MolFormer vocab)\n\n")
        if n_unk == 0:
            verdict = ("**Zero UNK tokens** — every chemical motif in 21k PFAS "
                       "is already in MolFormer's vocabulary. This supports the "
                       "claim that MolFormer's pretraining corpus covered "
                       "perfluoroalkyl chemistry well enough that further "
                       "domain adaptation on the narrow 11k-PFAS slice was "
                       "redundant or destructive of broader knowledge.")
        elif n_unk < n_total_tokens * 0.001:
            verdict = (f"Only {n_unk} UNK tokens out of {n_total_tokens:,} "
                       "(<0.1%) — essentially full vocabulary coverage. "
                       "Supports the negative-DA explanation.")
        else:
            verdict = (f"Non-trivial UNK rate ({100*n_unk/n_total_tokens:.2f}%) "
                       "— there is real PFAS-specific tokenisation gap. "
                       "The negative-DA result must have another explanation.")
        f.write(f"## Interpretation\n\n{verdict}\n\n")
        f.write(f"## Top 30 most-frequent PFAS tokens\n\n")
        f.write("| Rank | Token id | Token | Count |\n|---:|---:|---|---:|\n")
        for r, (tid, cnt) in enumerate(top, 1):
            f.write(f"| {r} | {tid} | `{id_to_tok.get(tid,'?')}` | {cnt:,} |\n")
    print(f"\nwrote {OUT_MD}")


if __name__ == "__main__":
    main()
