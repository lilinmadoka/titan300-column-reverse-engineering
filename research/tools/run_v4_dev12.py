#!/usr/bin/env python3
"""Collect and evaluate v4 pure-physics on full dev12 cohorts (12 L2 + 12 L3 seeds).

Saves per-seed measurements.json and pure_v4.json incrementally so interrupted runs resume
cleanly without re-collecting. Strictly respects <=3 workers and single-threaded BLAS.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "titan_next"))

import numpy as np
import physics as ph

L2_DEV12 = [735, 696, 75, 898, 146, 513, 714, 105, 232, 404, 556, 42]
L3_DEV12 = [722, 259, 700, 551, 910, 412, 846, 53, 371, 698, 909, 944]


def _load_v3_baselines(level: str) -> dict[int, dict]:
    fname = "ml_paired_dev12_L2.json" if level == "L2" else "ml_paired_dev12_v3_L3.json"
    p = ROOT / "outputs" / "titan_next" / fname
    if not p.exists():
        return {}
    d = json.loads(p.read_text())
    out = {}
    for r in d.get("results", []):
        arms = r.get("arms", {})
        out[int(r["seed"])] = {
            "v3_pure": float(arms.get("physics_v2_pure", {}).get("total", 0.0)),
            "v3_ml": float(arms.get("ml_full", {}).get("total", 0.0)),
        }
    return out


def _run_seed(args: tuple[str, int, str, bool]) -> dict:
    level, seed, run_subdir, refit = args
    ph.ensure_setup()
    from mlm3.column_oracle import ColumnOracle

    sdir = ROOT / "runs" / "titan_next" / run_subdir / level / f"seed_{seed}"
    sdir.mkdir(parents=True, exist_ok=True)
    mpath = sdir / "measurements.json"
    rpath = sdir / "pure_v4.json"

    expected_n = len(ph.design_v2(level))
    rec = None
    if mpath.exists():
        try:
            cand = json.loads(mpath.read_text())
            if len(cand.get("rows", [])) == expected_n:
                rec = cand
        except Exception:
            rec = None
    if rec is not None:
        collect_s = float(rec.get("collect_seconds", 0.0))
        cached_meas = True
    else:
        t0 = time.monotonic()
        col = ColumnOracle(level, seed)
        rec = ph.collect_v2(col, sdir, binning=2, overwrite=True)
        collect_s = time.monotonic() - t0
        cached_meas = False

    if rpath.exists() and not refit:
        return json.loads(rpath.read_text())

    t1 = time.monotonic()
    model = ph.TitanModelV2(level)
    sub, diag = model.fit_v2(rec["rows"])
    fit_s = time.monotonic() - t1

    ev = ph.evaluate_practice(
        {
            "team": "titan_next_v4_pure",
            "level": level,
            "seed": seed,
            "acquisitions": rec["budget_used"],
            "estimates": sub["estimates"],
            "identifiability": sub["identifiability"],
        }
    )
    worst = sorted(
        [
            (
                r["parameter"],
                round(abs(r["error"]) / r["prior_sigma"], 4),
                round(r["sigma"] / r["prior_sigma"], 4),
                bool(r["covered"]),
            )
            for r in ev["rows"]
        ],
        key=lambda t: -t[1],
    )[:5]

    out = {
        "level": level,
        "seed": seed,
        "cached_meas": cached_meas,
        "budget_used": float(rec["budget_used"]),
        "total": float(ev["total"]),
        "accuracy": float(ev["accuracy"]),
        "interval": float(ev["interval"]),
        "coverage": float(ev["coverage"]),
        "converged": bool(diag["converged"]),
        "xy_rms": float(diag["xy_rms"]),
        "au_rms": float(diag.get("au_rms") or 0.0),
        "rad_rms": float(diag.get("rad_rms") or 0.0),
        "au_matched": int(diag["au_matched"]),
        "au_total": int(diag["au_raw"]),
        "rad_used": int(diag["radius_used"]),
        "cur_used": int(diag["current_ratios"]),
        "collect_s": round(collect_s, 2),
        "fit_s": round(fit_s, 2),
        "worst": worst,
        "x_hat": diag["x_hat"],
        "sigma_over_prior": diag["sigma_over_prior"],
    }
    rpath.write_text(json.dumps(out, indent=2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--level", choices=["L2", "L3", "both"], required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--run-subdir", default="v4_dev12")
    ap.add_argument("--refit", action="store_true")
    args = ap.parse_args()

    workers = min(max(1, args.workers), 3)
    levels = ["L2", "L3"] if args.level == "both" else [args.level]

    for lvl in levels:
        seeds = L2_DEV12 if lvl == "L2" else L3_DEV12
        v3_base = _load_v3_baselines(lvl)
        t_start = time.monotonic()
        print(f"\n=== Running v4 pure-physics dev12 {lvl} ({len(seeds)} seeds, workers={workers}) ===", flush=True)
        results = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(_run_seed, (lvl, s, args.run_subdir, args.refit)): s for s in seeds}
            for fut in as_completed(futs):
                r = fut.result()
                results.append(r)
                b = v3_base.get(r["seed"], {})
                d_pure = r["total"] - b.get("v3_pure", 0.0)
                d_ml = r["total"] - b.get("v3_ml", 0.0)
                print(
                    f"  [{lvl} seed={r['seed']:3d}] TOTAL={r['total']:.4f} (acc={r['accuracy']:.4f} int={r['interval']:.4f} cov={r['coverage']:.3f}) "
                    f"| vs v3_pure={d_pure:+.4f} vs v3_ML={d_ml:+.4f} | conv={r['converged']} "
                    f"rms=({r['xy_rms']:.2f},{r['au_rms']:.2f},{r['rad_rms']:.2f}) t={r['collect_s']:.0f}+{r['fit_s']:.0f}s",
                    flush=True,
                )
        results.sort(key=lambda r: seeds.index(r["seed"]))
        totals = [r["total"] for r in results]
        accs = [r["accuracy"] for r in results]
        ints = [r["interval"] for r in results]
        covs = [r["coverage"] for r in results]
        v3_p = [v3_base[r["seed"]]["v3_pure"] for r in results if r["seed"] in v3_base]
        v3_m = [v3_base[r["seed"]]["v3_ml"] for r in results if r["seed"] in v3_base]
        summary = {
            "level": lvl,
            "cohort": "dev12",
            "seeds": seeds,
            "elapsed_s": round(time.monotonic() - t_start, 2),
            "n_seeds": len(results),
            "n_converged": sum(1 for r in results if r["converged"]),
            "total_mean": float(np.mean(totals)),
            "total_sd": float(np.std(totals, ddof=1)) if len(totals) > 1 else 0.0,
            "total_min": float(np.min(totals)),
            "total_max": float(np.max(totals)),
            "accuracy_mean": float(np.mean(accs)),
            "interval_mean": float(np.mean(ints)),
            "coverage_mean": float(np.mean(covs)),
            "v3_pure_mean": float(np.mean(v3_p)) if v3_p else None,
            "v3_ml_mean": float(np.mean(v3_m)) if v3_m else None,
            "delta_vs_v3_pure": float(np.mean(totals) - np.mean(v3_p)) if v3_p else None,
            "delta_vs_v3_ml": float(np.mean(totals) - np.mean(v3_m)) if v3_m else None,
            "wins_vs_v3_ml": sum(1 for r in results if r["seed"] in v3_base and r["total"] > v3_base[r["seed"]]["v3_ml"]),
            "results": results,
        }
        out_path = ROOT / "outputs" / "titan_next" / f"v4_pure_dev12_{lvl}.json"
        out_path.write_text(json.dumps(summary, indent=2))
        print(
            f"\n>>> {lvl} dev12 PURE v4 SUMMARY: mean={summary['total_mean']:.4f} (SD={summary['total_sd']:.4f}, "
            f"min={summary['total_min']:.4f}, max={summary['total_max']:.4f}) | acc={summary['accuracy_mean']:.4f} "
            f"int={summary['interval_mean']:.4f} cov={summary['coverage_mean']:.3f} | conv={summary['n_converged']}/{summary['n_seeds']} "
            f"| vs v3_pure={summary['delta_vs_v3_pure']:+.4f} vs v3_ML={summary['delta_vs_v3_ml']:+.4f} "
            f"(wins vs v3_ML: {summary['wins_vs_v3_ml']}/{summary['n_seeds']}) | saved -> {out_path.name}",
            flush=True,
        )


if __name__ == "__main__":
    main()
