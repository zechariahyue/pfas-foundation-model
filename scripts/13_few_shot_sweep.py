"""Task 10 — few-shot transfer sweep.

For each N in {10, 25, 50, 100, all}, retrain Stage-2 with `max_train_mols=N`
on each of the 5 Butina folds. Output goes to a dedicated subdir per N.
"""

from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

PROJECT = Path(r"d:/PFas")
SCRIPT = PROJECT / "plan_b/scripts/09_stage2_multitask_finetune.py"
CFG    = PROJECT / "plan_b/configs/finetune_v0_no_da.yaml"
OUT_BASE = PROJECT / "plan_b/outputs/molformer_few_shot"

GRID = [10, 25, 50, 100, None]   # None = all (167 train mols / fold)


def main():
    OUT_BASE.mkdir(parents=True, exist_ok=True)
    overall_t0 = time.time()
    for n in GRID:
        suffix = f"_n{n}" if n is not None else "_nall"
        sub_out_dir = OUT_BASE / f"n_{n if n is not None else 'all'}"
        sub_out_dir.mkdir(parents=True, exist_ok=True)
        print(f"\n=== N = {n if n else 'all'} ===", flush=True)
        for fold in range(5):
            cmd = [
                sys.executable, str(SCRIPT),
                "--config", str(CFG),
                "--fold", str(fold),
                "--out-suffix", suffix,
            ]
            if n is not None:
                cmd += ["--max-train-mols", str(n)]
            t0 = time.time()
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True)
            except subprocess.CalledProcessError as e:
                print(f"  fold {fold} FAILED: {e.stderr[-300:]}", flush=True)
                continue
            dt = time.time() - t0
            print(f"  fold {fold} done in {dt:.1f}s", flush=True)
        # Move generated fold_K_n*.json files into the per-N subfolder.
        src_dir = PROJECT / "plan_b/outputs/molformer_no_da_ft"
        for f in src_dir.glob(f"fold_*{suffix}.json"):
            f.replace(sub_out_dir / f.name)
        for f in src_dir.glob(f"fold_*_predictions.npz"):
            # Predictions get overwritten each run; we keep only the n=all ones
            if n is None:
                pass  # leave them in place (overwritten by all-N run)
    print(f"\ntotal sweep time: {(time.time()-overall_t0)/60:.1f} min",
          flush=True)


if __name__ == "__main__":
    main()
