"""One-shot final blind validation on the 14 reserved holdout seeds (8 L2 + 6 L3).

Strictly calls the frozen competition entry point tools/titan_next/client.py
(`solve_blind_column`, ml_mode='auto' -> ml_full) through a blind ColumnClient
proxy that exposes ONLY public acquisition APIs (never truth/nominal).
Post-hoc scoring runs strictly AFTER submission.json is written and validated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "tools" / "titan_next", ROOT / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import client as cl  # noqa: E402
import physics as ph  # noqa: E402
import protocol as pr  # noqa: E402


class _BlindOracleProxy:
    """Restricts ColumnOracle strictly to the public ColumnClient interface."""

    def __init__(self, oracle):
        self._o = oracle

    def state(self):
        return self._o.state()

    def info(self):
        return self._o.info() if hasattr(self._o, "info") else {"budget": 3000}

    def reset(self):
        return self._o.reset()

    def set_specimen(self, inserted: bool):
        return self._o.set_specimen(inserted)

    def set_lens(self, name: str, value: float):
        return self._o.set_lens(name, value)

    def set_deflector(self, name: str, x: float, y: float):
        return self._o.set_deflector(name, x, y)

    def acquire(self, *args, **kwargs):
        return self._o.acquire(*args, **kwargs)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _run_one_holdout(args: tuple[str, int, int]) -> dict:
    level, seed, binning = args
    ph.ensure_setup()
    from mlm3.column_oracle import ColumnOracle

    run_dir = pr.RUN_DIR / "final_holdout" / level / str(seed)
    run_dir.mkdir(parents=True, exist_ok=True)
    meas_path = run_dir / "measurements.json"
    sub_path = run_dir / "submission.json"
    fit_path = run_dir / "fit.json"
    ev_path = run_dir / "practice.json"

    t0 = time.monotonic()
    oracle = ColumnOracle(level, seed)
    proxy = _BlindOracleProxy(oracle)

    expected_n = len(ph.design_v2(level))
    has_full_meas = meas_path.exists() and len(json.loads(meas_path.read_text()).get("rows", [])) == expected_n

    # 1) Frozen competition blind entry point (ml_mode='auto' -> ml_full)
    if sub_path.exists() and fit_path.exists() and has_full_meas:
        sub = json.loads(sub_path.read_text())
        diag = json.loads(fit_path.read_text())
        elapsed_s = 0.0
    else:
        sub = cl.solve_blind_column(
            proxy,
            run_dir,
            team="TitanNextFinal",
            use_ml=True,
            ml_mode="auto",
            binning=binning,
            replay_measurements=meas_path if has_full_meas else None,
        )
        diag = json.loads(fit_path.read_text())
        elapsed_s = round(time.monotonic() - t0, 2)

    # 2) Post-hoc evaluation strictly AFTER blind submission.json is sealed
    ev = ph.evaluate_practice(sub)
    ev_path.write_text(json.dumps(ev, indent=2, allow_nan=False))

    # 3) Paired pure-physics replay on the exact same measurements.json (zero extra frames)
    pure_dir = run_dir / "physics_v2_pure"
    pure_dir.mkdir(parents=True, exist_ok=True)
    pure_sub_p = pure_dir / "submission.json"
    pure_fit_p = pure_dir / "fit.json"
    pure_ev_p = pure_dir / "practice.json"
    if pure_sub_p.exists() and pure_fit_p.exists() and pure_ev_p.exists():
        sub_pure = json.loads(pure_sub_p.read_text())
        diag_pure = json.loads(pure_fit_p.read_text())
        ev_pure = json.loads(pure_ev_p.read_text())
    else:
        sub_pure = cl.solve_blind_column(
            proxy,
            pure_dir,
            team="TitanNextFinalPure",
            use_ml=False,
            ml_mode="none",
            binning=binning,
            replay_measurements=meas_path,
        )
        diag_pure = json.loads(pure_fit_p.read_text())
        ev_pure = ph.evaluate_practice(sub_pure)
        pure_ev_p.write_text(json.dumps(ev_pure, indent=2, allow_nan=False))

    id_cnt = {c: sum(1 for v in sub["identifiability"].values() if v == c) for c in ("well", "coarse", "not")}
    id_pure = {c: sum(1 for v in sub_pure["identifiability"].values() if v == c) for c in ("well", "coarse", "not")}
    worst3 = sorted(ev["rows"], key=lambda r: 0.6 * r["accuracy"] + 0.4 * r["interval"])[:3]

    return {
        "level": level,
        "seed": seed,
        "acquisitions": int(sub["acquisitions"]),
        "elapsed_s": elapsed_s,
        "ml_full": {
            "converged": bool(diag["converged"]),
            "nfev": int(diag["nfev"]),
            "init_source": diag["initialization"]["source"],
            "total": round(float(ev["total"]), 5),
            "accuracy": round(float(ev["accuracy"]), 5),
            "interval": round(float(ev["interval"]), 5),
            "coverage": round(float(ev["coverage"]), 4),
            "mean_abs_z": round(float(ev["mean_abs_z"]), 3),
            "identifiability": id_cnt,
            "bound_hits": diag["bound_hits"],
            "valid_centroids": int(diag["valid_centroids"]),
            "au_matched": int(diag["au_matched"]),
            "au_raw": int(diag["au_raw"]),
            "radius_used": int(diag["radius_used"]),
            "worst3": [
                {
                    "param": w["parameter"],
                    "tot": round(0.6 * w["accuracy"] + 0.4 * w["interval"], 4),
                    "err_sp": round(abs(w["error"]) / w["prior_sigma"], 3),
                    "sig_sp": round(w["sigma"] / w["prior_sigma"], 3),
                    "cov": bool(w["covered"]),
                }
                for w in worst3
            ],
        },
        "physics_v2_pure": {
            "converged": bool(diag_pure["converged"]),
            "nfev": int(diag_pure["nfev"]),
            "total": round(float(ev_pure["total"]), 5),
            "accuracy": round(float(ev_pure["accuracy"]), 5),
            "interval": round(float(ev_pure["interval"]), 5),
            "coverage": round(float(ev_pure["coverage"]), 4),
            "identifiability": id_pure,
            "bound_hits": diag_pure["bound_hits"],
        },
    }


def _summarize_level(rows: list[dict], arm: str) -> dict:
    if not rows:
        return {}
    conv = [r[arm] for r in rows if r[arm]["converged"]]
    tots_all = [r[arm]["total"] if r[arm]["converged"] else 0.0 for r in rows]
    tots_ok = [d["total"] for d in conv]
    return {
        "n": len(rows),
        "converged": len(conv),
        "mean_total_with_fail0": round(float(np.mean(tots_all)), 5),
        "mean_total_conv": round(float(np.mean(tots_ok)), 5) if tots_ok else 0.0,
        "median_total_conv": round(float(np.median(tots_ok)), 5) if tots_ok else 0.0,
        "sd_total_conv": round(float(np.std(tots_ok, ddof=1)), 5) if len(tots_ok) > 1 else 0.0,
        "min_total_conv": round(float(np.min(tots_ok)), 5) if tots_ok else 0.0,
        "max_total_conv": round(float(np.max(tots_ok)), 5) if tots_ok else 0.0,
        "mean_accuracy": round(float(np.mean([d["accuracy"] for d in conv])), 5) if conv else 0.0,
        "mean_interval": round(float(np.mean([d["interval"] for d in conv])), 5) if conv else 0.0,
        "mean_coverage": round(float(np.mean([d["coverage"] for d in conv])), 4) if conv else 0.0,
        "mean_well": round(float(np.mean([d["identifiability"]["well"] for d in conv])), 2) if conv else 0.0,
        "total_not": int(sum(d["identifiability"]["not"] for d in conv)),
        "total_bound_hits": int(sum(len(d["bound_hits"]) for d in conv)),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="One-shot final blind validation on 14 reserved holdout seeds.")
    ap.add_argument("--user-approved-final-holdout", action="store_true", required=True)
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--binning", type=int, default=2)
    args = ap.parse_args()
    if not args.user_approved_final_holdout:
        raise RuntimeError("Explicit --user-approved-final-holdout flag is required.")

    frozen_files = [
        ROOT / "tools/titan_next/physics.py",
        ROOT / "tools/titan_next/ml_module.py",
        ROOT / "tools/titan_next/client.py",
        ROOT / "outputs/titan_next/models/ml_L2.json",
        ROOT / "outputs/titan_next/models/ml_L3.json",
    ]
    frozen_sha256 = {str(p.relative_to(ROOT)): _sha256(p) for p in frozen_files}

    tasks = [("L2", s, args.binning) for s in pr.RESERVED_HOLDOUT_L2] + [
        ("L3", s, args.binning) for s in pr.RESERVED_HOLDOUT_L3
    ]
    out_path = pr.OUT_DIR / "final_holdout_validation.json"
    t0 = time.monotonic()
    results: list[dict] = []
    order = {(lvl, s): i for i, (lvl, s, _) in enumerate(tasks)}

    print(
        f"[FINAL HOLDOUT] Starting blind validation on {len(tasks)} untouched seeds "
        f"(8 L2 + 6 L3, workers={args.workers})...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=min(args.workers, len(tasks))) as pool:
        futs = {pool.submit(_run_one_holdout, t): (t[0], t[1]) for t in tasks}
        for fut in as_completed(futs):
            res = fut.result()
            results.append(res)
            results.sort(key=lambda r: order[(r["level"], r["seed"])])
            mf = res["ml_full"]
            pp = res["physics_v2_pure"]
            print(
                f"[HOLDOUT {len(results):2d}/{len(tasks)}] {res['level']} seed={res['seed']:3d} ({res['acquisitions']}f) | "
                f"ml_full: tot={mf['total']:.5f} (acc={mf['accuracy']:.4f}, itv={mf['interval']:.4f}, cov={mf['coverage']:.3f}, "
                f"well={mf['identifiability']['well']}, not={mf['identifiability']['not']}, conv={mf['converged']}, nfev={mf['nfev']}) | "
                f"pure: tot={pp['total']:.5f} | delta={mf['total']-pp['total']:+.5f}",
                flush=True,
            )
            l2_rows = [r for r in results if r["level"] == "L2"]
            l3_rows = [r for r in results if r["level"] == "L3"]
            payload = {
                "generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
                "frozen_code_and_model_sha256": frozen_sha256,
                "held_out_L2": list(pr.RESERVED_HOLDOUT_L2),
                "held_out_L3": list(pr.RESERVED_HOLDOUT_L3),
                "elapsed_s": round(time.monotonic() - t0, 1),
                "summary": {
                    "L2": {
                        "ml_full": _summarize_level(l2_rows, "ml_full"),
                        "physics_v2_pure": _summarize_level(l2_rows, "physics_v2_pure"),
                    },
                    "L3": {
                        "ml_full": _summarize_level(l3_rows, "ml_full"),
                        "physics_v2_pure": _summarize_level(l3_rows, "physics_v2_pure"),
                    },
                },
                "results": results,
            }
            out_path.write_text(json.dumps(payload, indent=2) + "\n")

    print("\n=== FINAL HOLDOUT SUMMARY (14 UNTOUCHED SEEDS) ===", flush=True)
    print(json.dumps(payload["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
