"""Task 6 — sweep Morgan+RF baseline across all 156 ToxCast endpoints.

Loads each labels.csv from data_cache/toxcast_pfas/, runs Morgan+RF under
scaffold-out 5-fold CV, persists per-endpoint metrics to
outputs/baseline_morgan_rf/<id>.json, and aggregates a leaderboard CSV.

Run:
    python d:/PFas/plan_b/scripts/07_baseline_sweep.py

Resumable: skips endpoints that already have a JSON output.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pandas as pd

PROJECT = Path(r"d:/PFas")
sys.path.insert(0, str(PROJECT / "plan_b/src"))
from pfas_b.baselines import run_endpoint  # noqa: E402

LABELS_DIR = PROJECT / "plan_b/data_cache/toxcast_pfas"
OUT_DIR = PROJECT / "plan_b/outputs/baseline_morgan_rf"
LEADERBOARD = PROJECT / "plan_b/outputs/baseline_morgan_rf_leaderboard.csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    csvs = sorted(LABELS_DIR.glob("aeid_*.csv"))
    print(f"endpoints to sweep: {len(csvs)}", flush=True)

    started = time.time()
    n_done = 0
    n_skipped = 0
    n_failed = 0

    for i, p in enumerate(csvs, start=1):
        endpoint_id = p.stem
        out_json = OUT_DIR / f"{endpoint_id}.json"
        if out_json.exists():
            n_skipped += 1
            continue
        try:
            t0 = time.time()
            run_endpoint(p)
            dt = time.time() - t0
            n_done += 1
            print(f"  [{i:>3}/{len(csvs)}] {endpoint_id:<14}  "
                  f"{dt:>5.1f}s  done={n_done}  skip={n_skipped}  fail={n_failed}",
                  flush=True)
        except Exception as e:
            n_failed += 1
            print(f"  [{i:>3}/{len(csvs)}] {endpoint_id:<14}  FAILED: {e}",
                  flush=True)
            (OUT_DIR / f"{endpoint_id}.error.txt").write_text(str(e), encoding="utf-8")

    elapsed = time.time() - started
    print(f"\nsweep complete in {elapsed/60:.1f} min  "
          f"(done={n_done}, skipped={n_skipped}, failed={n_failed})", flush=True)

    # --- Build leaderboard ---
    rows = []
    for j in OUT_DIR.glob("aeid_*.json"):
        try:
            data = json.loads(j.read_text(encoding="utf-8"))
            agg = data["aggregate"]
            rows.append({
                "endpoint_id": data["endpoint_id"],
                "label_kind": data["label_kind"],
                "n_total": data["n_total"],
                "auroc_mean": agg.get("auroc_mean"),
                "auroc_std": agg.get("auroc_std"),
                "auprc_mean": agg.get("auprc_mean"),
                "auprc_std": agg.get("auprc_std"),
            })
        except Exception:
            continue
    if rows:
        df = pd.DataFrame(rows).sort_values("auroc_mean", ascending=False)
        df.to_csv(LEADERBOARD, index=False)
        print(f"wrote leaderboard to {LEADERBOARD} ({len(df):,} endpoints)",
              flush=True)
        print("\nTop 10 by AUROC:")
        print(df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
