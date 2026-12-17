from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "titan_next"))
import physics as ph  # noqa: E402


def run_one(args: tuple[str, int, str]) -> dict:
    level, seed, run_subdir = args
    ph.ensure_setup()
    from mlm3.column_oracle import ColumnOracle

    out_dir = ROOT / "runs" / "titan_next" / run_subdir / level / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    meas_path = out_dir / "measurements.json"
    if meas_path.exists():
        rec = json.loads(meas_path.read_text())
    else:
        col = ColumnOracle(level, seed)
        rec = ph.collect_v2(col, out_dir, binning=2, overwrite=True)

    t0 = time.monotonic()
    m = ph.TitanModelV2(level)
    sub, diag = m.fit_v2(rec["rows"])
    fit_s = round(time.monotonic() - t0, 2)
    full_sub = {
        "team": "titan_next_v4_pilot",
        "level": level,
        "seed": seed,
        "acquisitions": rec["budget_used"],
        "estimates": sub["estimates"],
        "identifiability": sub["identifiability"],
    }
    ev = ph.evaluate_practice(full_sub)
    worst = sorted(
        [
            (r["parameter"], abs(r["error"]) / r["prior_sigma"], r["sigma"] / r["prior_sigma"], bool(r["covered"]))
            for r in ev["rows"]
        ],
        key=lambda t: -t[1],
    )[:5]
    return {
        "level": level,
        "seed": seed,
        "images": rec["images"],
        "budget_used": rec["budget_used"],
        "collect_s": rec.get("collect_seconds", 0.0),
        "fit_s": fit_s,
        "total": ev["total"],
        "accuracy": ev["accuracy"],
        "calibration": ev.get("uncertainty_calibration", ev.get("calibration", 0.0)),
        "identifiability": ev.get("identifiability", 0.0),
        "coverage": ev["coverage"],
        "converged": diag["converged"],
        "au_matched": f"{diag['au_matched']}/{diag['au_raw']}",
        "rad_used": diag["radius_used"],
        "cur_used": diag["current_ratios"],
        "xy_rms": round(diag["xy_rms"], 3),
        "au_rms": round(diag["au_rms"], 3) if diag["au_rms"] is not None else None,
        "rad_rms": round(diag["rad_rms"], 3) if diag["rad_rms"] is not None else None,
        "worst": worst,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--run-subdir", default="v4_dev12")
    ap.add_argument("--seeds-l2", default="71,209,987")
    ap.add_argument("--seeds-l3", default="412,722,868")
    args = ap.parse_args()

    for lvl in ("L2", "L3"):
        sc = ph.design_v2(lvl)
        n_img = sum(1 if r["kind"] == "current" else max(1, int(r.get("reps", 1))) for r in sc)
        cost = sum(
            (1 if r["kind"] == "current" else max(1, int(r.get("reps", 1))))
            * ph.acquisition_cost(*ph.choose_exposure_and_binning(r, binning=2))
            for r in sc
        )
        n_au = sum(1 for r in sc if r["kind"] == "au")
        n_cur = sum(1 for r in sc if r["kind"] == "current")
        n_rad = sum(1 for r in sc if r.get("use_radius"))
        n_b1 = sum(1 for r in sc if r.get("binning") == 1)
        print(
            f"v4 {lvl}: {len(sc)} settings ({n_au} Au, {n_cur} cur, {n_rad} rad, {n_b1} bin1) | "
            f"{n_img} imgs | {cost:.2f} full eq ({cost/30:.1f}% of 3000)",
            flush=True,
        )

    v3_base = {}
    for lvl, fn in [("L2", "ml_paired_dev12_L2.json"), ("L3", "ml_paired_dev12_v3_L3.json")]:
        p = ROOT / "outputs" / "titan_next" / fn
        if p.exists():
            d = json.loads(p.read_text())
            for r in d.get("results", []):
                v3_base[(lvl, int(r["seed"]))] = r.get("arms", {})

    tasks = []
    if args.seeds_l2:
        tasks += [("L2", int(s), args.run_subdir) for s in args.seeds_l2.split(",") if s.strip()]
    if args.seeds_l3:
        tasks += [("L3", int(s), args.run_subdir) for s in args.seeds_l3.split(",") if s.strip()]

    t0 = time.monotonic()
    with ProcessPoolExecutor(max_workers=min(args.workers, 3)) as ex:
        results = list(ex.map(run_one, tasks))
    elapsed = time.monotonic() - t0

    print(f"\n=== v4 PURE PHYSICS vs v3 PURE PHYSICS & v3+ML (elapsed={elapsed:.1f}s) ===", flush=True)
    for lvl in ("L2", "L3"):
        sub_r = [r for r in results if r["level"] == lvl]
        if not sub_r:
            continue
        v4_m = float(np.mean([r["total"] for r in sub_r]))
        v3p_m = float(np.mean([v3_base.get((lvl, r["seed"]), {}).get("physics_v2_pure", {}).get("total", 0.0) for r in sub_r]))
        v3m_m = float(np.mean([v3_base.get((lvl, r["seed"]), {}).get("ml_full", {}).get("total", 0.0) for r in sub_r]))
        print(f"\n--- {lvl} ({len(sub_r)} seeds): v4_pure={v4_m:.4f} | v3_pure={v3p_m:.4f} (delta={v4_m - v3p_m:+.4f}) | v3_ML={v3m_m:.4f} (delta={v4_m - v3m_m:+.4f}) ---")
        for r in sub_r:
            arms = v3_base.get((lvl, r["seed"]), {})
            bp = arms.get("physics_v2_pure", {})
            bm = arms.get("ml_full", {})
            bp_tot = bp.get("total", 0.0)
            bm_tot = bm.get("total", 0.0)
            print(
                f"  seed={r['seed']:3d}: v4_pure={r['total']:.4f} (acc={r['accuracy']:.4f} cov={r['coverage']:.3f}) "
                f"| v3_pure={bp_tot:.4f} ({r['total']-bp_tot:+.4f}) | v3_ML={bm_tot:.4f} ({r['total']-bm_tot:+.4f}) | "
                f"conv={r['converged']} au={r['au_matched']} rad={r['rad_used']} cur={r['cur_used']} "
                f"rms=({r['xy_rms']},{r['au_rms']},{r['rad_rms']}) t={r['collect_s']}+{r['fit_s']}s"
            )
            print("     worst:", [(k, round(e, 3), round(s, 3), c) for k, e, s, c in r["worst"]])


if __name__ == "__main__":
    main()
