"""One-pass check on four additional public simulations outside all previous splits."""

import hashlib
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from collect_dev import ROOT, ext, titan_l1
from compare import (
    OUT,
    arms_for,
    evaluate,
    read,
    rel,
    save,
    sha,
    summarize,
    titan_blind,
)

BASE = ROOT / "runs/reliability/new"
PLAN = OUT / "new_plan.json"


def protocol():
    old = read(ROOT / "outputs/holdout80/protocol.json")
    exclude = set(old["excluded"]).union(*old["samples"].values())
    order = sorted(
        set(range(1000)) - exclude,
        key=lambda s: hashlib.sha256(f"titan:pre15:{s}".encode()).hexdigest(),
    )
    paths = [ROOT / "src" / n for n in old["sha256"]] + [
        ROOT / "src/titan_reliable.py",
        OUT / "nominal_c3.json",
        OUT / "nominal_other.json",
        Path(__file__),
        Path(__file__).with_name("compare.py"),
    ]
    return {
        "scope": "Pre-event local spot check only; not used for development. No replacements. Freeze before collection, score all at end.",
        "selection": "Next four titan:pre15 IDs after excluding all history, reserved IDs and the 80-column cohort",
        "samples": {"L3": order[:2], "L2": order[2:4]},
        "primary": {"L2": "weighted", "L3": "candidate"},
        "secondary": "L2 candidate (C3 calibration only)",
        "metrics": "Pass count, paired score with local zero on failure, successful coverage, interval, C3 error. Do not reselect parameters or model on this set.",
        "hashes": {str(p.relative_to(ROOT)): sha(p) for p in paths},
    }


def worker(level, seed, arm):
    if seed not in read(PLAN)["samples"][level]:
        raise ValueError("Unplanned case")
    titan_l1.setup()
    d = BASE / level / str(seed)
    if arm == "observe":
        from mlm3.column_oracle import ColumnOracle

        col = ColumnOracle(level, seed)
        schema = col.hidden_parameters()
        rec = rel.collect(col, d)
        if rec["seed"] != seed or col.state()["acquisitions"] != len(rel.plan(level)):
            raise ValueError("Invalid collection")
        save(
            d / "session.json",
            {"schema": schema, "measurements": sha(d / "measurements.json")},
        )
        return
    meta = read(d / "session.json")
    if meta["measurements"] != sha(d / "measurements.json") or arm not in arms_for(
        level
    ):
        raise ValueError("Changed readings or unexpected arm")
    rec = read(d / "measurements.json")
    target = d / arm
    if target.exists():
        raise FileExistsError(target)
    if arm == "baseline":
        sub = ext.solve(rec, target)
    else:
        sub = rel.solve(
            rec,
            target,
            meta["schema"],
            reference=read(OUT / "nominal_c3.json") if level == "L2" else None,
            discrepancy=read(OUT / "nominal_other.json") if arm == "weighted" else None,
        )
    fit = read(target / "fit.json")
    if not fit["converged"]:
        raise RuntimeError("No convergence")
    count = len(rel.plan(level))
    titan_blind.validate(
        sub,
        {"seed": seed, "level": level, "budget": count, "acquisitions": count},
        meta["schema"],
        count,
    )
    save(
        target / "receipt.json",
        {
            "sha256": sha(target / "submission.json"),
            "rank": fit["measured_rank"],
            "frames": count,
        },
    )


def launch(level, seed, arm):
    d = BASE / level / str(seed)
    log = BASE / f"{level}_{seed}_{arm}.log"
    with log.open("x") as f:
        try:
            status = subprocess.run(
                [sys.executable, __file__, level, str(seed), arm],
                stdout=f,
                stderr=f,
                timeout=1800,
            ).returncode
        except subprocess.TimeoutExpired:
            status = 124
    row = {"level": level, "seed": seed, "arm": arm, "status": status}
    if arm != "observe":
        row["converged"] = status == 0
        if status == 0:
            row.update(read(d / arm / "receipt.json"))
    if (d / "measurements.json").exists():
        row["observed"] = read(d / "measurements.json")["acquisitions"]
        row["measurements_sha256"] = sha(d / "measurements.json")
    print(row, flush=True)
    return row


def run():
    if PLAN.exists():
        raise FileExistsError("Do not rerun a sealed plan")
    BASE.mkdir(parents=True)
    p = protocol()
    save(PLAN, p)
    print(p["samples"], flush=True)
    futures = []
    with (
        ThreadPoolExecutor(max_workers=2) as collectors,
        ThreadPoolExecutor(max_workers=5) as solvers,
    ):
        for level, seeds in p["samples"].items():
            observed = [collectors.submit(launch, level, s, "observe") for s in seeds]
            for job in observed:
                row = job.result()
                for arm in arms_for(level):
                    if row["status"]:
                        futures.append(row | {"arm": arm, "converged": False})
                    else:
                        futures.append(solvers.submit(launch, level, row["seed"], arm))
    rows = [r if isinstance(r, dict) else r.result() for r in futures]
    if protocol() != p:
        raise ValueError("Protocol changed")
    save(OUT / "new_seal.json", rows)
    score()


def score():
    if read(PLAN) != protocol():
        raise ValueError("Protocol changed")
    titan_l1.setup()
    rows = read(OUT / "new_seal.json")
    expected = [
        (l, s, a)
        for l, ids in read(PLAN)["samples"].items()
        for s in ids
        for a in arms_for(l)
    ]
    if [(r["level"], r["seed"], r["arm"]) for r in rows] != expected:
        raise ValueError("Incomplete check")
    for r in rows:
        d = BASE / r["level"] / str(r["seed"])
        if r["converged"]:
            path = d / r["arm"] / "submission.json"
            if (
                sha(path) != r["sha256"]
                or sha(d / "measurements.json") != r["measurements_sha256"]
            ):
                raise ValueError("Seal mismatch")
            metrics, params = evaluate(path)
            r.update(
                metrics,
                c3=params["c3_lens.z_mm"],
                missed=[k for k, v in params.items() if not v["covered"]],
            )
    summary = {
        l: {
            a: summarize([r for r in rows if r["level"] == l and r["arm"] == a])
            for a in arms_for(l)
        }
        for l in ("L3", "L2")
    }
    print(summary)
    save(OUT / "new_results.json", {"summary": summary, "rows": rows})


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    elif sys.argv[1] == "score":
        score()
    else:
        if read(PLAN) != protocol():
            raise ValueError("Check plan mismatch")
        worker(sys.argv[1], int(sys.argv[2]), sys.argv[3])
