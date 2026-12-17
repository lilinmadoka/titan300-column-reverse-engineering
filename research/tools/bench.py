"""Parallel, strictly-isolated benchmark runner for tools/titan_next.

Runs paired benchmarks on the 12 fresh unseen L2 dev seeds and 12 fresh unseen L3
dev seeds (defined in outputs/titan_next/protocol.json), plus optional legacy dev
regression [244, 979, 424, 308]. Strictly blocks the 14 reserved final holdout seeds
unless explicitly invoked with --final-holdout-approved.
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


def _collect_and_fit_v2_worker(args: tuple[str, int, str, int, bool]) -> dict:
    level, seed, cohort, binning, run_ablations = args
    pr.assert_not_reserved_holdout(level, seed)
    ph.ensure_setup()
    from mlm3.column_oracle import ColumnOracle

    run_dir = pr.RUN_DIR / cohort / level / str(seed)
    meas_path = run_dir / "measurements.json"
    t0 = time.monotonic()
    expected_n = len(ph.design_v2(level))
    rec = None
    if meas_path.exists():
        cand = json.loads(meas_path.read_text())
        if len(cand.get("rows", [])) == expected_n:
            rec = cand
            collect_s = float(rec.get("collect_seconds", 0.0))
    if rec is None:
        col = ColumnOracle(level, seed)
        rec = ph.collect_v2(col, run_dir, binning=binning, overwrite=True)
        collect_s = time.monotonic() - t0

    m = ph.TitanModelV2(level)
    arms_out = {}

    def run_arm(arm_name: str, use_au: bool, use_radius: bool) -> dict:
        tf0 = time.monotonic()
        sub, diag = m.fit_v2(rec["rows"], use_au=use_au, use_radius=use_radius)
        fit_s = round(time.monotonic() - tf0, 2)
        sub.update(
            team="TitanNext",
            level=level,
            seed=seed,
            acquisitions=rec["acquisitions"],
        )
        arm_dir = run_dir / arm_name
        arm_dir.mkdir(parents=True, exist_ok=True)
        (arm_dir / "submission.json").write_text(json.dumps(sub, indent=2, allow_nan=False))
        (arm_dir / "fit.json").write_text(json.dumps(diag, indent=2, allow_nan=False))
        ev = ph.evaluate_practice(sub)
        (arm_dir / "practice.json").write_text(json.dumps(ev, indent=2, allow_nan=False))
        id_cnt = {c: sum(1 for v in sub["identifiability"].values() if v == c) for c in ("well", "coarse", "not")}
        worst = sorted(ev["rows"], key=lambda r: 0.6 * r["accuracy"] + 0.4 * r["interval"])[:3]
        return {
            "arm": arm_name,
            "level": level,
            "seed": seed,
            "acquisitions": rec["acquisitions"],
            "collect_s": round(collect_s, 2),
            "fit_s": fit_s,
            "converged": diag["converged"],
            "nfev": diag["nfev"],
            "total": round(float(ev["total"]), 5),
            "accuracy": round(float(ev["accuracy"]), 5),
            "interval": round(float(ev["interval"]), 5),
            "coverage": round(float(ev["coverage"]), 4),
            "mean_abs_z": round(float(ev["mean_abs_z"]), 3),
            "identifiability": id_cnt,
            "valid_centroids": diag["valid_centroids"],
            "direct_8192": diag["direct_8192_centroids"],
            "au_matched": diag["au_matched"],
            "au_raw": diag["au_raw"],
            "radius_used": diag["radius_used"],
            "xy_rms": round(float(diag["xy_rms"]), 3),
            "au_rms": round(float(diag["au_rms"]), 3) if diag["au_rms"] is not None else None,
            "rad_rms": round(float(diag["rad_rms"]), 3) if diag["rad_rms"] is not None else None,
            "bound_hits": diag["bound_hits"],
            "worst3": [
                {
                    "param": w["parameter"],
                    "tot": round(0.6 * w["accuracy"] + 0.4 * w["interval"], 3),
                    "err_sp": round(abs(w["error"]) / w["prior_sigma"], 3),
                    "sig_sp": round(w["sigma"] / w["prior_sigma"], 3),
                    "cov": w["covered"],
                }
                for w in worst
            ],
        }

    arms_out["physics_v2"] = run_arm("physics_v2", use_au=True, use_radius=True)
    if run_ablations:
        arms_out["ablate_no_radius"] = run_arm("ablate_no_radius", use_au=True, use_radius=False)
        arms_out["ablate_no_au_no_rad"] = run_arm("ablate_no_au_no_rad", use_au=False, use_radius=False)
    return {"level": level, "seed": seed, "arms": arms_out}


def _collect_and_fit_reliable_baseline_worker(args: tuple[str, int, str]) -> dict:
    """Run sealed src/titan_reliable.py baseline on the exact same fresh dev seeds (read-only import)."""
    level, seed, cohort = args
    pr.assert_not_reserved_holdout(level, seed)
    ph.ensure_setup()
    import titan_reliable as rel
    from mlm3.column_oracle import ColumnOracle

    base_dir = pr.RUN_DIR / f"{cohort}_reliable_baseline" / level / str(seed)
    meas_path = base_dir / "measurements.json"
    t0 = time.monotonic()
    expected_n = len(rel.plan(level))
    rec = None
    if meas_path.exists():
        cand = json.loads(meas_path.read_text())
        if len(cand.get("rows", [])) == expected_n:
            rec = cand
    if rec is None:
        import shutil
        if base_dir.exists():
            shutil.rmtree(base_dir)
        col = ColumnOracle(level, seed)
        rec = rel.collect(col, base_dir)
    collect_s = round(time.monotonic() - t0, 2)

    out_arms = {}
    if level == "L2":
        c3_ref = json.loads((ROOT / "outputs" / "reliability" / "nominal_c3.json").read_text())
        other_ref = json.loads((ROOT / "outputs" / "reliability" / "nominal_other.json").read_text())
        arm_cfgs = [
            ("rel_raw", rec["rows"]),
            ("rel_c3_only", rel.correct_c3(rec["rows"], c3_ref)),
            ("rel_weighted", rel.model_noise(rel.correct_c3(rec["rows"], c3_ref), other_ref)),
        ]
    else:
        arm_cfgs = [("rel_candidate", rec["rows"])]

    for arm_name, rows_in in arm_cfgs:
        tf0 = time.monotonic()
        try:
            sub, diag = rel.Model(level).fit_candidate(rows_in)
            fit_s = round(time.monotonic() - tf0, 2)
            sub.update(team="TitanReliable", level=level, seed=seed, acquisitions=rec["acquisitions"])
            arm_dir = base_dir / arm_name
            arm_dir.mkdir(parents=True, exist_ok=True)
            (arm_dir / "submission.json").write_text(json.dumps(sub, indent=2, allow_nan=False))
            (arm_dir / "fit.json").write_text(json.dumps(diag, indent=2, allow_nan=False))
            ev = ph.evaluate_practice(sub)
            (arm_dir / "practice.json").write_text(json.dumps(ev, indent=2, allow_nan=False))
            id_cnt = {c: sum(1 for v in sub["identifiability"].values() if v == c) for c in ("well", "coarse", "not")}
            out_arms[arm_name] = {
                "arm": arm_name,
                "level": level,
                "seed": seed,
                "acquisitions": rec["acquisitions"],
                "collect_s": collect_s,
                "fit_s": fit_s,
                "converged": bool(diag["converged"]),
                "nfev": int(diag["nfev"]),
                "total": round(float(ev["total"]), 5),
                "accuracy": round(float(ev["accuracy"]), 5),
                "interval": round(float(ev["interval"]), 5),
                "coverage": round(float(ev["coverage"]), 4),
                "identifiability": id_cnt,
                "bound_hits": diag["bound_hits"],
            }
        except Exception as exc:
            out_arms[arm_name] = {
                "arm": arm_name,
                "level": level,
                "seed": seed,
                "converged": False,
                "error": f"{type(exc).__name__}: {exc}",
                "total": 0.0,
            }
    return {"level": level, "seed": seed, "arms": out_arms}


def summarize_results(results: list[dict]) -> dict:
    by_arm: dict[str, list[dict]] = {}
    for item in results:
        for arm_name, row in item["arms"].items():
            by_arm.setdefault(arm_name, []).append(row)
    summary = {}
    for arm, rows in by_arm.items():
        conv = [r for r in rows if r.get("converged")]
        tots_all = [r["total"] if r.get("converged") else 0.0 for r in rows]
        tots_ok = [r["total"] for r in conv]
        summary[arm] = {
            "n": len(rows),
            "converged": len(conv),
            "mean_total_with_fail0": round(float(np.mean(tots_all)), 5),
            "mean_total_conv": round(float(np.mean(tots_ok)), 5) if tots_ok else 0.0,
            "sd_total_conv": round(float(np.std(tots_ok, ddof=1)), 5) if len(tots_ok) > 1 else 0.0,
            "min_total_conv": round(float(np.min(tots_ok)), 5) if tots_ok else 0.0,
            "median_total_conv": round(float(np.median(tots_ok)), 5) if tots_ok else 0.0,
            "mean_accuracy": round(float(np.mean([r["accuracy"] for r in conv])), 5) if conv else 0.0,
            "mean_interval": round(float(np.mean([r["interval"] for r in conv])), 5) if conv else 0.0,
            "mean_coverage": round(float(np.mean([r["coverage"] for r in conv])), 4) if conv else 0.0,
            "mean_well": round(float(np.mean([r["identifiability"]["well"] for r in conv])), 2) if conv else 0.0,
            "total_bound_hits": int(sum(len(r.get("bound_hits", [])) for r in conv)),
        }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["v2", "reliable_baseline"], required=True)
    ap.add_argument("--level", choices=["L2", "L3"], required=True)
    ap.add_argument("--cohort", choices=["dev12", "dev12_v3", "legacy4"], default="dev12")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--binning", type=int, default=2)
    ap.add_argument("--ablations", action="store_true")
    ap.add_argument("--resume", action="store_true", help="Keep completed seeds from existing output JSON")
    args = ap.parse_args()

    proto = pr.load_protocol()
    if args.cohort in ("dev12", "dev12_v3"):
        seeds = proto["dev_L2"] if args.level == "L2" else proto["dev_L3"]
    else:
        seeds = proto["legacy_dev_regression"]

    for s in seeds:
        pr.assert_not_reserved_holdout(args.level, s)

    t0 = time.monotonic()
    results = []
    if args.mode == "v2":
        worker = _collect_and_fit_v2_worker
        out_file = pr.OUT_DIR / f"bench_v2_{args.cohort}_{args.level}.json"
    else:
        worker = _collect_and_fit_reliable_baseline_worker
        out_file = pr.OUT_DIR / f"bench_reliable_{args.cohort}_{args.level}.json"

    done_seeds = set()
    if args.resume and out_file.exists():
        prev = json.loads(out_file.read_text())
        for r in prev.get("results", []):
            if r["seed"] in seeds:
                results.append(r)
                done_seeds.add(r["seed"])
        results.sort(key=lambda r: seeds.index(r["seed"]))
        print(f"[resume] Loaded {len(done_seeds)}/{len(seeds)} completed seeds from {out_file.name}", flush=True)

    todo_seeds = [s for s in seeds if s not in done_seeds]
    if args.mode == "v2":
        tasks = [(args.level, s, args.cohort, args.binning, args.ablations) for s in todo_seeds]
    else:
        tasks = [(args.level, s, args.cohort) for s in todo_seeds]

    if tasks:
        with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
            futs = {pool.submit(worker, t): t[1] for t in tasks}
            for fut in as_completed(futs):
                seed = futs[fut]
                res = fut.result()
                results.append(res)
                results.sort(key=lambda r: seeds.index(r["seed"]))
                arm_str = " | ".join(
                    f"{a}: tot={d.get('total', 0):.4f} acc={d.get('accuracy', 0):.4f} itv={d.get('interval', 0):.4f} cov={d.get('coverage', 0):.3f} conv={d.get('converged')} bnd={len(d.get('bound_hits', []))}"
                    for a, d in res["arms"].items()
                )
                print(f"[{args.mode} {args.level} {len(results):2d}/{len(seeds)}] seed={seed:3d} -> {arm_str}", flush=True)
                payload = {
                    "mode": args.mode,
                    "level": args.level,
                    "cohort": args.cohort,
                    "seeds": seeds,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    "summary": summarize_results(results),
                    "results": results,
                }
                out_file.write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps(summarize_results(results), indent=2), flush=True)


if __name__ == "__main__":
    main()
