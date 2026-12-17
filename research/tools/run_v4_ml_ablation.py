#!/usr/bin/env python3
"""Strictly paired dev12 ablation of v4 pure-physics vs v4 offline-NominalModel ML bundles.

Evaluates on the exact cached measurements.json files from runs/titan_next/v4_dev12/
with zero extra oracle acquisitions:
  - v4_pure: exact-map physics with fixed 1.6x uncertainty factor
  - v4_cal_only: exact-map physics + offline LOCO-CV ScoreOptimalCalibrator (ML-3)
  - v4_ml_full: exact-map physics + ML-1 warm-start + ML-2 (if gated) + ML-3 calibrator
Also compares directly against archived v3 dev12 baselines (ml_paired_dev12_*.json).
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
sys.path.insert(0, str(ROOT / "tools" / "titan_next"))

import ml_module as mm
import physics as ph

L2_DEV12 = [735, 696, 75, 898, 146, 513, 714, 105, 232, 404, 556, 42]
L3_DEV12 = [722, 259, 700, 551, 910, 412, 846, 53, 371, 698, 909, 944]


def _ablate_seed(args: tuple[str, int, str, str]) -> dict:
    level, seed, run_subdir, prefix = args
    ph.ensure_setup()
    sdir = ROOT / "runs" / "titan_next" / run_subdir / level / f"seed_{seed}"
    rec = json.loads((sdir / "measurements.json").read_text())
    ml = mm.TitanMLRuntime.load(level, prefix=prefix)
    m = ph.TitanModelV2(level)

    # Pure physics baseline (reuse saved pure_v4.json if present for x_hat/sigma, or refit)
    pure_p = sdir / "pure_v4.json"
    if pure_p.exists():
        pure = json.loads(pure_p.read_text())
        # Re-evaluate calibrated uncertainty instantaneously on the EXACT same pure_v4 x_hat & std_raw!
        x_hat = np.asarray(pure["x_hat"], dtype=float)
        std_raw = np.array([pure["sigma_over_prior"][f"{n}.{k}"] for n, k in m.keys], dtype=float)
        diag_stub = {"xy_rms": pure["xy_rms"], "au_rms": pure["au_rms"]}
        std_cal = ml.calibrate_sigma(m.keys, x_hat, std_raw, diag_stub)
        vals = m.center + m.prior * x_hat
        est_cal, ids_cal = {}, {}
        for (n, k), v, p, s_c in zip(m.keys, vals, m.prior, std_cal):
            sig = float(p * min(1.0, max(1e-6, float(s_c))))
            est_cal.setdefault(n, {})[k] = [float(v), sig]
            r = sig / float(p)
            ids_cal[f"{n}.{k}"] = "well" if r < 0.1 else "coarse" if r < 0.5 else "not"
        ev_cal = ph.evaluate_practice({
            "team": "v4_cal_only",
            "level": level,
            "seed": seed,
            "acquisitions": rec["budget_used"],
            "estimates": est_cal,
            "identifiability": ids_cal,
        })
        arm_pure = {
            "total": round(float(pure["total"]), 5),
            "accuracy": round(float(pure["accuracy"]), 5),
            "interval": round(float(pure["interval"]), 5),
            "coverage": round(float(pure["coverage"]), 4),
            "converged": bool(pure["converged"]),
        }
        arm_cal = {
            "total": round(float(ev_cal["total"]), 5),
            "accuracy": round(float(ev_cal["accuracy"]), 5),
            "interval": round(float(ev_cal["interval"]), 5),
            "coverage": round(float(ev_cal["coverage"]), 4),
            "converged": bool(pure["converged"]),
        }
    else:
        sub_p, diag_p = m.fit_v2(rec["rows"])
        ev_p = ph.evaluate_practice({
            "team": "v4_pure", "level": level, "seed": seed,
            "acquisitions": rec["budget_used"], "estimates": sub_p["estimates"], "identifiability": sub_p["identifiability"],
        })
        arm_pure = {
            "total": round(float(ev_p["total"]), 5), "accuracy": round(float(ev_p["accuracy"]), 5),
            "interval": round(float(ev_p["interval"]), 5), "coverage": round(float(ev_p["coverage"]), 4),
            "converged": bool(diag_p["converged"]),
        }
        sub_c, diag_c = m.fit_v2(rec["rows"], sigma_calibrator=ml.calibrate_sigma)
        ev_c = ph.evaluate_practice({
            "team": "v4_cal_only", "level": level, "seed": seed,
            "acquisitions": rec["budget_used"], "estimates": sub_c["estimates"], "identifiability": sub_c["identifiability"],
        })
        arm_cal = {
            "total": round(float(ev_c["total"]), 5), "accuracy": round(float(ev_c["accuracy"]), 5),
            "interval": round(float(ev_c["interval"]), 5), "coverage": round(float(ev_c["coverage"]), 4),
            "converged": bool(diag_c["converged"]),
        }

    # Full ML arm (warm_start + gated bias + calibrated sigma)
    t0 = time.monotonic()
    sub_f, diag_f = m.fit_v2(
        rec["rows"],
        bias_fn=ml.bias_fn if ml._bias_frames else None,
        warm_start_fn=ml.warm_start,
        sigma_calibrator=ml.calibrate_sigma_post_bias,
    )
    fit_s = round(time.monotonic() - t0, 2)
    ev_f = ph.evaluate_practice({
        "team": "v4_ml_full", "level": level, "seed": seed,
        "acquisitions": rec["budget_used"], "estimates": sub_f["estimates"], "identifiability": sub_f["identifiability"],
    })
    arm_full = {
        "total": round(float(ev_f["total"]), 5),
        "accuracy": round(float(ev_f["accuracy"]), 5),
        "interval": round(float(ev_f["interval"]), 5),
        "coverage": round(float(ev_f["coverage"]), 4),
        "converged": bool(diag_f["converged"]),
        "init_source": diag_f["initialization"]["source"],
        "nfev": int(diag_f["nfev"]),
        "fit_s": fit_s,
    }
    return {"level": level, "seed": seed, "arms": {"v4_pure": arm_pure, "v4_cal_only": arm_cal, "v4_ml_full": arm_full}}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["L2", "L3", "both"], default="both")
    ap.add_argument("--prefix", default="ml_v4_")
    ap.add_argument("--run-subdir", default="v4_dev12")
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()

    levels = ["L2", "L3"] if args.level == "both" else [args.level]
    for lvl in levels:
        seeds = L2_DEV12 if lvl == "L2" else L3_DEV12
        results = []
        with ProcessPoolExecutor(max_workers=min(args.workers, 3)) as ex:
            futs = {ex.submit(_ablate_seed, (lvl, s, args.run_subdir, args.prefix)): s for s in seeds}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                a = r["arms"]
                print(
                    f"  [{lvl} seed={r['seed']:3d}] pure={a['v4_pure']['total']:.4f}(cov={a['v4_pure']['coverage']:.3f}) | "
                    f"cal={a['v4_cal_only']['total']:.4f}(itv={a['v4_cal_only']['interval']:.4f},cov={a['v4_cal_only']['coverage']:.3f}) | "
                    f"full={a['v4_ml_full']['total']:.4f}(init={a['v4_ml_full']['init_source']},t={a['v4_ml_full']['fit_s']}s)",
                    flush=True,
                )
        results.sort(key=lambda r: seeds.index(r["seed"]))
        summary = {}
        for arm in ("v4_pure", "v4_cal_only", "v4_ml_full"):
            tots = [r["arms"][arm]["total"] for r in results]
            accs = [r["arms"][arm]["accuracy"] for r in results]
            itvs = [r["arms"][arm]["interval"] for r in results]
            covs = [r["arms"][arm]["coverage"] for r in results]
            summary[arm] = {
                "mean_total": round(float(np.mean(tots)), 5),
                "sd_total": round(float(np.std(tots, ddof=1)), 5),
                "min_total": round(float(np.min(tots)), 5),
                "max_total": round(float(np.max(tots)), 5),
                "mean_accuracy": round(float(np.mean(accs)), 5),
                "mean_interval": round(float(np.mean(itvs)), 5),
                "mean_coverage": round(float(np.mean(covs)), 4),
            }
        out = {"level": lvl, "prefix": args.prefix, "seeds": seeds, "summary": summary, "results": results}
        out_p = ROOT / "outputs" / "titan_next" / f"v4_ml_paired_dev12_{lvl}.json"
        out_p.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\n=== {lvl} v4 PAIRED ML ABLATION SUMMARY ===\n{json.dumps(summary, indent=2)}\nSaved -> {out_p.name}", flush=True)


if __name__ == "__main__":
    main()
