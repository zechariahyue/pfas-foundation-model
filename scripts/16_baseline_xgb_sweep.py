"""W1 fix — XGBoost single-task baseline sweep over all 156 ToxCast endpoints.

Identical setup to the RF sweep (script 07) except `model_kind="xgb"`.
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
OUT_DIR = PROJECT / "plan_b/outputs/baseline_morgan_xgb"
LEADERBOARD = PROJECT / "plan_b/outputs/baseline_morgan_xgb_leaderboard.csv"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    csvs = sorted(LABELS_DIR.glob("aeid_*.csv"))
    print(f"endpoints to sweep with XGBoost: {len(csvs)}", flush=True)

    started = time.time()
    n_done = n_skipped = n_failed = 0
    for i, p in enumerate(csvs, start=1):
        endpoint_id = p.stem
        out_json = OUT_DIR / f"{endpoint_id}.json"
        if out_json.exists():
            n_skipped += 1
            continue
        try:
            t0 = time.time()
            run_endpoint(p, model_kind="xgb")
            n_done += 1
            print(f"  [{i:>3}/{len(csvs)}] {endpoint_id:<14}  "
                  f"{time.time()-t0:>5.1f}s  done={n_done}  fail={n_failed}",
                  flush=True)
        except Exception as e:
            n_failed += 1
            print(f"  [{i:>3}/{len(csvs)}] {endpoint_id:<14}  FAILED: {e}",
                  flush=True)
            (OUT_DIR / f"{endpoint_id}.error.txt").write_text(str(e), encoding="utf-8")

    print(f"\nsweep done in {(time.time()-started)/60:.1f} min  "
          f"(done={n_done}, skipped={n_skipped}, failed={n_failed})", flush=True)

    rows = []
    for j in OUT_DIR.glob("aeid_*.json"):
        try:
            d = json.loads(j.read_text(encoding="utf-8"))
            agg = d["aggregate"]
            rows.append({
                "endpoint_id": d["endpoint_id"],
                "n_total": d["n_total"],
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
        print(f"wrote leaderboard to {LEADERBOARD} ({len(df):,} endpoints)")
        print(f"mean AUROC across endpoints: {df['auroc_mean'].mean():.4f}")


if __name__ == "__main__":
    main()
