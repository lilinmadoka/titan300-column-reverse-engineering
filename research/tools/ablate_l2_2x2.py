"""Track B: 2x2 factorial isolation ablation on L2 (C1/C2=0 x gun drive).

Tests the four exact 75-frame L2 arms on fresh unseen dev_L2 seeds:
  - original   : C1/C2=1.0 on MINI/OBJ, gun=1.5
  - C1_C2_only : C1/C2=0.0 on MINI/OBJ, gun=1.5
  - drive_only : C1/C2=1.0 on MINI/OBJ, gun=1.1
  - both       : C1/C2=0.0 on MINI/OBJ, gun=1.1 (isolate=True)
Reports main effects and exact interaction (both - C1_C2_only - drive_only + original).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools" / "titan_next", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import physics as ph  # noqa: E402
import protocol as pr  # noqa: E402
import titan_extended as ext  # noqa: E402


def make_2x2_design(arm: str) -> list[dict]:
    rows = ext.design("L2", isolate=False)
    for row in rows:
        if ext.MINI in row["settings"] or ext.OBJ in row["settings"]:
            if arm in ("C1_C2_only", "both"):
                row["settings"].update({ext.C1: 0.0, ext.C2: 0.0})
            if arm in ("drive_only", "both") and row["coil"] == ext.GUN:
                row["drive"] = 1.1
    return rows


def _run_seed_arm(args: tuple[int, str]) -> dict:
    seed, arm = args
    pr.assert_not_reserved_holdout("L2", seed)
    ph.ensure_setup()
    from mlm3.column_oracle import ColumnOracle

    out_dir = pr.RUN_DIR / "ablate_2x2" / str(seed) / arm
    out_dir.mkdir(parents=True, exist_ok=True)
    meas_path = out_dir / "measurements.json"

    if meas_path.exists():
        rec = json.loads(meas_path.read_text())
    else:
        col = ColumnOracle("L2", seed)
        plan = make_2x2_design(arm)
        rows = []
        try:
            for st in plan:
                rows.append(ext.observe(col, st, "L2"))
        finally:
            col.reset()
        rec = {"level": "L2", "seed": seed, "arm": arm, "acquisitions": len(rows), "rows": rows}
        meas_path.write_text(json.dumps(rec, indent=2, allow_nan=False))

    sub, diag = ext.ColumnModel("L2").fit(rec["rows"])
    sub.update(team="TitanNext2x2", level="L2", seed=seed, acquisitions=rec["acquisitions"])
    ev = ph.evaluate_practice(sub)
    (out_dir / "submission.json").write_text(json.dumps(sub, indent=2, allow_nan=False))
    (out_dir / "practice.json").write_text(json.dumps(ev, indent=2, allow_nan=False))
    return {
        "seed": seed,
        "arm": arm,
        "converged": bool(diag["converged"]),
        "valid_centroids": int(diag["valid_centroids"]),
        "total": round(float(ev["total"]), 5),
        "accuracy": round(float(ev["accuracy"]), 5),
        "interval": round(float(ev["interval"]), 5),
        "coverage": round(float(ev["coverage"]), 4),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    proto = pr.load_protocol()
    seeds = proto["dev_L2"][: args.n_seeds]
    arms = ("original", "C1_C2_only", "drive_only", "both")
    tasks = [(s, a) for s in seeds for a in arms]

    t0 = time.monotonic()
    rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(_run_seed_arm, t) for t in tasks]
        for fut in as_completed(futs):
            r = fut.result()
            rows.append(r)
            print(
                f"[2x2 {len(rows):2d}/{len(tasks)}] seed={r['seed']} arm={r['arm']:10s} "
                f"tot={r['total']:.4f} acc={r['accuracy']:.4f} itv={r['interval']:.4f} "
                f"cov={r['coverage']:.3f} valid={r['valid_centroids']}/75",
                flush=True,
            )

    by_seed = {s: {} for s in seeds}
    for r in rows:
        by_seed[r["seed"]][r["arm"]] = r

    prim, inter, eff_c12, eff_drv = [], [], [], []
    for s in seeds:
        d = by_seed[s]
        o, c, dr, b = d["original"]["total"], d["C1_C2_only"]["total"], d["drive_only"]["total"], d["both"]["total"]
        prim.append(b - o)
        eff_c12.append(c - o)
        eff_drv.append(dr - o)
        inter.append(b - c - dr + o)

    summary = {
        "seeds": seeds,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "arm_means": {
            a: {
                "mean_total": round(float(np.mean([by_seed[s][a]["total"] for s in seeds])), 5),
                "mean_valid": round(float(np.mean([by_seed[s][a]["valid_centroids"] for s in seeds])), 2),
                "mean_coverage": round(float(np.mean([by_seed[s][a]["coverage"] for s in seeds])), 4),
            }
            for a in arms
        },
        "effects": {
            "primary_both_minus_orig": round(float(np.mean(prim)), 5),
            "c1_c2_only_minus_orig": round(float(np.mean(eff_c12)), 5),
            "drive_only_minus_orig": round(float(np.mean(eff_drv)), 5),
            "interaction_both_minus_c12_minus_drv_plus_orig": round(float(np.mean(inter)), 5),
        },
        "per_seed": by_seed,
    }
    out_path = pr.OUT_DIR / "l2_2x2_ablation.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("\n=== L2 2x2 SUMMARY ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_seed"}, indent=2))


if __name__ == "__main__":
    main()
