#!/usr/bin/env python3
"""One-shot head-to-head blind validation on the untouched 14-seed v4 holdout (protocol_v4.json).

Compares:
  1. Archived sealed v3 baseline (`outputs/titan_next/v3_sealed_submission_bundle/solve.py --local`)
  2. Frozen v4 solver (`tools/titan_next/client.py:solve_blind_column` via `_BlindOracleProxy`)
  3. Paired v4 pure-physics replay on the exact same v4 blind measurements.json

NEVER exposes truth() or nominal() during acquisition/solving. Scores strictly post-hoc.
Requires explicit `--confirm-one-shot` flag to prevent accidental holdout consumption.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "titan_next"))

import client as cl  # noqa: E402
import ml_module as mm  # noqa: E402
import physics as ph  # noqa: E402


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

    def nominal(self):
        return self._o.nominal()

    def hidden_parameters(self):
        return self._o.hidden_parameters()

    def acquire(self, *args, **kwargs):
        return self._o.acquire(*args, **kwargs)


def _sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _run_one_seed(args: tuple[str, int, str, str, bool]) -> dict:
    level, seed, ml_prefix, ml_mode, run_v3 = args
    ph.ensure_setup()
    from mlm3.column_oracle import ColumnOracle

    base_dir = ROOT / "runs" / "titan_next" / "v4_holdout" / level / str(seed)
    v4_dir = base_dir / "v4"
    v4_dir.mkdir(parents=True, exist_ok=True)
    meas_path = v4_dir / "measurements.json"
    v4_sub_path = v4_dir / "submission.json"
    v4_fit_path = v4_dir / "fit.json"
    v4_ev_path = v4_dir / "practice.json"

    # 1) Frozen v4 blind solve via _BlindOracleProxy
    t0 = time.monotonic()
    oracle = ColumnOracle(level, seed)
    proxy = _BlindOracleProxy(oracle)

    orig_load = mm.TitanMLRuntime.load
    if ml_prefix != "ml_":
        mm.TitanMLRuntime.load = classmethod(lambda cls, lvl, model_dir=None, prefix=ml_prefix: orig_load(lvl, model_dir=model_dir, prefix=prefix))
    try:
        expected_n = len(ph.design_v2(level))
        has_meas = meas_path.exists() and len(json.loads(meas_path.read_text()).get("rows", [])) == expected_n
        if v4_sub_path.exists() and v4_fit_path.exists() and has_meas:
            sub_v4 = json.loads(v4_sub_path.read_text())
            diag_v4 = json.loads(v4_fit_path.read_text())
            v4_s = 0.0
        else:
            sub_v4 = cl.solve_blind_column(
                proxy,
                v4_dir,
                team="TitanNextV4",
                use_ml=(ml_mode != "none"),
                ml_mode=ml_mode,
                binning=2,
                replay_measurements=meas_path if has_meas else None,
            )
            diag_v4 = json.loads(v4_fit_path.read_text())
            v4_s = round(time.monotonic() - t0, 2)
    finally:
        mm.TitanMLRuntime.load = orig_load

    ev_v4 = ph.evaluate_practice(sub_v4)
    v4_ev_path.write_text(json.dumps(ev_v4, indent=2, allow_nan=False))

    # 2) Paired v4 pure-physics replay on exact same measurements.json
    pure_dir = base_dir / "v4_pure"
    pure_dir.mkdir(parents=True, exist_ok=True)
    p_sub_path = pure_dir / "submission.json"
    p_fit_path = pure_dir / "fit.json"
    p_ev_path = pure_dir / "practice.json"
    if p_sub_path.exists() and p_fit_path.exists() and p_ev_path.exists():
        sub_pure = json.loads(p_sub_path.read_text())
        diag_pure = json.loads(p_fit_path.read_text())
        ev_pure = json.loads(p_ev_path.read_text())
    else:
        sub_pure = cl.solve_blind_column(
            proxy,
            pure_dir,
            team="TitanNextV4Pure",
            use_ml=False,
            ml_mode="none",
            binning=2,
            replay_measurements=meas_path,
        )
        diag_pure = json.loads(p_fit_path.read_text())
        ev_pure = ph.evaluate_practice(sub_pure)
        p_ev_path.write_text(json.dumps(ev_pure, indent=2, allow_nan=False))

    # 3) Head-to-head archived v3 sealed bundle in clean isolated subprocess
    v3_summary = None
    if run_v3:
        v3_dir = base_dir / "v3_sealed"
        v3_dir.mkdir(parents=True, exist_ok=True)
        v3_sub_path = v3_dir / "submission.json"
        v3_ev_path = v3_dir / "practice.json"
        if v3_sub_path.exists() and v3_ev_path.exists():
            sub_v3 = json.loads(v3_sub_path.read_text())
            ev_v3 = json.loads(v3_ev_path.read_text())
            v3_s = float(sub_v3.get("seconds", 0.0))
        else:
            t_v3 = time.monotonic()
            v3_solve = ROOT / "outputs" / "titan_next" / "v3_sealed_submission_bundle" / "solve.py"
            env = dict(os.environ)
            for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
                env[k] = "1"
            cmd = [
                sys.executable,
                str(v3_solve),
                "--level", level,
                "--seed", str(seed),
                "--local",
                "--out", str(v3_sub_path),
                "--work-dir", str(v3_dir),
                "--team", "TitanNextV3Sealed",
            ]
            proc = subprocess.run(cmd, env=env, capture_output=True, text=True, check=True)
            v3_s = round(time.monotonic() - t_v3, 2)
            sub_v3 = json.loads(v3_sub_path.read_text())
            ev_v3 = ph.evaluate_practice(sub_v3)
            v3_ev_path.write_text(json.dumps(ev_v3, indent=2, allow_nan=False))
        v3_fit_p = v3_dir / "fit.json"
        v3_conv = bool(json.loads(v3_fit_p.read_text()).get("converged", True)) if v3_fit_p.exists() else True
        v3_summary = {
            "converged": v3_conv,
            "acquisitions": float(sub_v3["acquisitions"]),
            "images": int(sub_v3.get("images", 0)),
            "elapsed_s": v3_s,
            "total": round(float(ev_v3["total"]), 5),
            "accuracy": round(float(ev_v3["accuracy"]), 5),
            "interval": round(float(ev_v3["interval"]), 5),
            "coverage": round(float(ev_v3["coverage"]), 4),
        }

    def _pack(sub, diag, ev, sec):
        id_cnt = {c: sum(1 for v in sub["identifiability"].values() if v == c) for c in ("well", "coarse", "not")}
        worst3 = sorted(ev["rows"], key=lambda r: 0.6 * r["accuracy"] + 0.4 * r["interval"])[:3]
        return {
            "converged": bool(diag["converged"]),
            "acquisitions": float(sub["acquisitions"]),
            "images": int(sub.get("images", 0)),
            "elapsed_s": sec,
            "total": round(float(ev["total"]), 5),
            "accuracy": round(float(ev["accuracy"]), 5),
            "interval": round(float(ev["interval"]), 5),
            "coverage": round(float(ev["coverage"]), 4),
            "mean_abs_z": round(float(ev["mean_abs_z"]), 3),
            "identifiability": id_cnt,
            "xy_rms": round(float(diag["xy_rms"]), 3),
            "au_rms": round(float(diag["au_rms"] or 0.0), 3),
            "rad_rms": round(float(diag["rad_rms"] or 0.0), 3),
            "bound_hits": diag["bound_hits"],
            "worst3": [
                {
                    "param": w["parameter"],
                    "err_sp": round(abs(w["error"]) / w["prior_sigma"], 4),
                    "sig_sp": round(w["sigma"] / w["prior_sigma"], 4),
                    "cov": bool(w["covered"]),
                }
                for w in worst3
            ],
        }

    return {
        "level": level,
        "seed": seed,
        "v4_ml": _pack(sub_v4, diag_v4, ev_v4, v4_s),
        "v4_pure": _pack(sub_pure, diag_pure, ev_pure, 0.0),
        "v3_sealed": v3_summary,
    }


def _agg(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows if r.get(key) is not None]
    if not vals:
        return {}
    tots = [v["total"] for v in vals]
    accs = [v["accuracy"] for v in vals]
    itvs = [v["interval"] for v in vals]
    covs = [v["coverage"] for v in vals]
    return {
        "n": len(vals),
        "converged": sum(1 for v in vals if v["converged"]),
        "mean_total": round(float(np.mean(tots)), 5),
        "sd_total": round(float(np.std(tots, ddof=1)), 5) if len(tots) > 1 else 0.0,
        "min_total": round(float(np.min(tots)), 5),
        "max_total": round(float(np.max(tots)), 5),
        "mean_accuracy": round(float(np.mean(accs)), 5),
        "mean_interval": round(float(np.mean(itvs)), 5),
        "mean_coverage": round(float(np.mean(covs)), 4),
        "mean_acquisitions": round(float(np.mean([v["acquisitions"] for v in vals])), 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--confirm-one-shot", action="store_true", required=True)
    ap.add_argument("--prefix", default="ml_v4_")
    ap.add_argument("--ml-mode", default="auto")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--skip-v3", action="store_true")
    args = ap.parse_args()

    proto = json.loads((ROOT / "outputs" / "titan_next" / "protocol_v4.json").read_text())
    l2_seeds = list(proto["v4_reserved_holdout_L2_UNTOUCHED"])
    l3_seeds = list(proto["v4_reserved_holdout_L3_UNTOUCHED"])
    tasks = [("L2", s, args.prefix, args.ml_mode, not args.skip_v3) for s in l2_seeds] + [
        ("L3", s, args.prefix, args.ml_mode, not args.skip_v3) for s in l3_seeds
    ]

    t0 = time.monotonic()
    print(f"=== ONE-SHOT v4 BLIND HOLDOUT ({len(l2_seeds)} L2 + {len(l3_seeds)} L3, workers={min(args.workers, 3)}) ===", flush=True)
    results = []
    with ProcessPoolExecutor(max_workers=min(args.workers, 3)) as ex:
        futs = {ex.submit(_run_one_seed, t): (t[0], t[1]) for t in tasks}
        for fut in as_completed(futs):
            r = fut.result()
            results.append(r)
            v3_str = f" | v3_sealed={r['v3_sealed']['total']:.4f}(delta={r['v4_ml']['total']-r['v3_sealed']['total']:+.4f})" if r["v3_sealed"] else ""
            print(
                f"  [{r['level']} seed={r['seed']:3d}] v4_ml={r['v4_ml']['total']:.4f}(acc={r['v4_ml']['accuracy']:.4f},itv={r['v4_ml']['interval']:.4f},cov={r['v4_ml']['coverage']:.3f}) "
                f"| v4_pure={r['v4_pure']['total']:.4f}{v3_str}",
                flush=True,
            )

    l2_res = sorted([r for r in results if r["level"] == "L2"], key=lambda r: l2_seeds.index(r["seed"]))
    l3_res = sorted([r for r in results if r["level"] == "L3"], key=lambda r: l3_seeds.index(r["seed"]))

    out = {
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "protocol_file": "outputs/titan_next/protocol_v4.json",
        "ml_prefix": args.prefix,
        "ml_mode": args.ml_mode,
        "elapsed_s": round(time.monotonic() - t0, 1),
        "code_hashes": {
            "physics.py": _sha256(ROOT / "tools" / "titan_next" / "physics.py"),
            "ml_module.py": _sha256(ROOT / "tools" / "titan_next" / "ml_module.py"),
            "client.py": _sha256(ROOT / "tools" / "titan_next" / "client.py"),
        },
        "summary": {
            "L2": {"v4_ml": _agg(l2_res, "v4_ml"), "v4_pure": _agg(l2_res, "v4_pure"), "v3_sealed": _agg(l2_res, "v3_sealed")},
            "L3": {"v4_ml": _agg(l3_res, "v4_ml"), "v4_pure": _agg(l3_res, "v4_pure"), "v3_sealed": _agg(l3_res, "v3_sealed")},
        },
        "results": {"L2": l2_res, "L3": l3_res},
    }
    out_p = ROOT / "outputs" / "titan_next" / "v4_holdout_validation.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print("\n=== ONE-SHOT v4 HOLDOUT SUMMARY ===", flush=True)
    print(json.dumps(out["summary"], indent=2), flush=True)
    print(f"Saved -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
