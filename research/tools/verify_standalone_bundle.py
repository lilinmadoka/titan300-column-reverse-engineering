#!/usr/bin/env python3
"""Detached clean-room zero-sklearn live HTTP E2E verification of tools/titan_next/submission_bundle.

Copies tools/titan_next/submission_bundle/ to a fresh temporary directory outside the repo,
launches real HTTP column_oracle servers in both `mlm3` and `tem_twin3_only` (EDMORE-only,
zero mlm3 importable) modes using runs/titan_next/clean_venv/bin/python (zero sklearn),
executes solve.py over HTTP on L1/L2/L3 (seed=3), scores outputs against official score(),
and saves outputs/titan_next/standalone_bundle_verification.json.
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

_SCORE_LOCK = threading.Lock()

ROOT = Path(__file__).resolve().parents[2]
BUNDLE_SRC = ROOT / "tools" / "titan_next" / "submission_bundle"
CLEAN_PY = ROOT / "runs" / "titan_next" / "clean_venv" / "bin" / "python"
EDMORE = ROOT / "external" / "verified" / "EDMORE"
MLM3 = ROOT / "external" / "verified" / "MLM3_Challenges"
OUT_PATH = ROOT / "outputs" / "titan_next" / "standalone_bundle_verification.json"

THREAD_ENV = {
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "NUMBA_NUM_THREADS": "1",
}


def _wait_for_port(host: str, port: int, timeout_s: float = 30.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with socket.create_connection((host, port), timeout=0.5):
                return
        except OSError:
            time.sleep(0.2)
    raise RuntimeError(f"Server on {host}:{port} did not become ready within {timeout_s}s")


def _run_case(mode: str, level: str, seed: int, port: int, bundle_copy: Path, out_dir: Path) -> dict:
    env = os.environ.copy()
    env.update(THREAD_ENV)
    env["EDMORE"] = str(EDMORE)
    if mode == "mlm3":
        env["PYTHONPATH"] = f"{MLM3}:{EDMORE / 'vendor' / 'talos-twin'}:{EDMORE / 'vendor' / 'emtwin'}"
        server_mod = "mlm3.column_oracle.server"
    elif mode == "tem_twin3_only":
        env["PYTHONPATH"] = f"{EDMORE / 'vendor' / 'talos-twin'}:{EDMORE / 'vendor' / 'emtwin'}"
        server_mod = "tem_twin3.column_oracle.server"
    else:
        raise ValueError(mode)

    server_cmd = [
        "nice", "-n", "10",
        str(CLEAN_PY), "-m", server_mod,
        "--level", level, "--seed", str(seed), "--port", str(port),
    ]
    out_json = out_dir / f"{mode}_{level}_{seed}.json"
    srv = subprocess.Popen(
        server_cmd, cwd="/tmp", env=env,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
    )
    try:
        _wait_for_port("127.0.0.1", port, timeout_s=30.0)
        t0 = time.monotonic()
        client_cmd = [
            "nice", "-n", "10",
            str(CLEAN_PY), str(bundle_copy / "solve.py"),
            "--level", level, "--seed", str(seed),
            "--url", f"http://127.0.0.1:{port}",
            "--out", str(out_json),
            "--team", f"TitanNextV4_{mode}",
        ]
        cp = subprocess.run(
            client_cmd, cwd="/tmp", env=env,
            capture_output=True, text=True, timeout=1800,
        )
        wall_s = round(time.monotonic() - t0, 2)
        if cp.returncode != 0:
            raise RuntimeError(f"{mode} {level} seed={seed} failed rc={cp.returncode}:\nSTDOUT:\n{cp.stdout}\nSTDERR:\n{cp.stderr}")
    finally:
        srv.terminate()
        try:
            srv.wait(timeout=5)
        except subprocess.TimeoutExpired:
            srv.kill()

    sub = json.loads(out_json.read_text())

    # Score using official score() serialized via lock (Numba workqueue is not multi-thread safe)
    with _SCORE_LOCK:
        for p in (str(MLM3), str(EDMORE / "vendor" / "talos-twin"), str(EDMORE / "vendor" / "emtwin"), str(BUNDLE_SRC)):
            if p not in sys.path:
                sys.path.insert(0, p)
        from mlm3.column_oracle.oracle import ColumnOracle
        from mlm3.column_oracle.score import score as official_score
        from mlm3.column_oracle.identifiability import NominalModel
        import client as cl

        orc = ColumnOracle(level=level, seed=seed)
        nm = NominalModel(level)
        sc = official_score(sub, orc.truth(), orc.nominal())
        cov_hits = 0
        for r in sc["rows"]:
            n, k = r["parameter"].split(".")
            sig = float(sub["estimates"][n][k][1])
            if abs(float(r["error"])) <= 1.959963984540054 * sig:
                cov_hits += 1
        sc["coverage"] = cov_hits / max(len(sc["rows"]), 1)
        id_counts = {"well": 0, "coarse": 0, "not": 0}
        id_mismatches = 0
        n_params = 0
        for el, ps in sub["estimates"].items():
            for k, pair in ps.items():
                n_params += 1
                sp = cl.prior_sigma(k, nm.public_nominal[el])
                exp_id = cl.classify_identifiability(pair[1], sp)
                got_id = sub["identifiability"][f"{el}.{k}"]
                id_counts[got_id] = id_counts.get(got_id, 0) + 1
                if exp_id != got_id:
                    id_mismatches += 1

    return {
        "mode": mode,
        "level": level,
        "seed": seed,
        "keys": sorted(sub.keys()),
        "images": int(sub["images"]),
        "acquisitions": float(sub["acquisitions"]),
        "seconds": float(sub["seconds"]),
        "wall_s": wall_s,
        "stdout": cp.stdout.strip(),
        "stderr": cp.stderr.strip(),
        "total": round(float(sc["total"]), 5),
        "accuracy": round(float(sc["accuracy"]), 5),
        "interval": round(float(sc["interval"]), 5),
        "coverage": round(float(sc["coverage"]), 5),
        "id_counts": id_counts,
        "id_mismatches": id_mismatches,
        "n_params": n_params,
    }


def main() -> None:
    # Verify clean_venv truly has no sklearn
    cp_sk = subprocess.run(
        [str(CLEAN_PY), "-c", "import sklearn"],
        capture_output=True, text=True,
    )
    sklearn_installed = (cp_sk.returncode == 0)
    if sklearn_installed:
        raise RuntimeError("Expected clean_venv to have zero sklearn installed!")

    cases = [
        ("mlm3", "L1", 3, 8791),
        ("tem_twin3_only", "L1", 3, 8792),
        ("tem_twin3_only", "L2", 3, 8793),
        ("tem_twin3_only", "L3", 3, 8794),
    ]

    with tempfile.TemporaryDirectory(prefix="titan_clean_bundle_v4_") as td:
        td_path = Path(td)
        bundle_copy = td_path / "submission_bundle"
        out_dir = td_path / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)
        shutil.copytree(BUNDLE_SRC, bundle_copy)

        results_map = {}
        # Limit concurrency to 2 pairs (strictly <= 3-4 workers)
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as ex:
            futs = {
                ex.submit(_run_case, mode, lvl, seed, port, bundle_copy, out_dir): (mode, lvl, seed)
                for mode, lvl, seed, port in cases
            }
            for fut in concurrent.futures.as_completed(futs):
                key = futs[fut]
                res = fut.result()
                results_map[key] = res
                print(
                    f"[DONE] {res['mode']:14s} {res['level']} seed={res['seed']} "
                    f"imgs={res['images']} acq={res['acquisitions']:.3f} wall={res['wall_s']:.1f}s "
                    f"total={res['total']:.5f} acc={res['accuracy']:.5f} itv={res['interval']:.5f} "
                    f"cov={res['coverage']:.4f} id={res['id_counts']}",
                    flush=True,
                )

        ordered = [results_map[(m, l, s)] for m, l, s, _ in cases]
        all_passed = all(
            r["id_mismatches"] == 0 and r["total"] >= 0.95 and r["acquisitions"] <= 3000.0
            for r in ordered
        )
        payload = {
            "generated_utc": time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime()),
            "version": "v4",
            "python": str(CLEAN_PY),
            "sklearn_installed": sklearn_installed,
            "detached_bundle_tested": True,
            "all_passed": all_passed,
            "results": ordered,
        }
        OUT_PATH.write_text(json.dumps(payload, indent=2))
        print(f"Saved {OUT_PATH} (all_passed={all_passed})", flush=True)


if __name__ == "__main__":
    main()
