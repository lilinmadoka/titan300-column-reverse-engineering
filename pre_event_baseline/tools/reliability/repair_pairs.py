"""Complete the old L2 arm without editing observations, seeds or solver code."""

import sys

from check_new import BASE, OUT, PLAN, protocol, read, save, sha, titan_blind, titan_l1
from collect_dev import ext
from legacy import for_baseline


def replay(seed):
    plan = read(PLAN)
    if plan != protocol() or seed not in plan["samples"]["L2"]:
        raise ValueError("Not an approved L2 check")
    d = BASE / "L2" / str(seed)
    meta = read(d / "session.json")
    record = d / "measurements.json"
    if sha(record) != meta["measurements"]:
        raise ValueError("Changed measurements")
    rec = for_baseline(read(record))
    if rec["seed"] != seed:
        raise ValueError("Wrong seed")
    out = d / "legacy_view"
    out.mkdir()
    titan_l1.setup()
    sub = ext.solve(rec, out)
    fit = read(out / "fit.json")
    info = {"level": "L2", "seed": seed, "acquisitions": 75, "budget": 75}
    titan_blind.validate(sub, info, meta["schema"], 75)
    row = {
        "level": "L2",
        "seed": seed,
        "arm": "baseline",
        "directory": "legacy_view",
        "frames": 75,
        "observed": 75,
        "measurements_sha256": sha(record),
        "rank": fit["measured_rank"],
        "converged": fit["converged"],
        "status": 0 if fit["converged"] else 1,
    }
    if fit["converged"]:
        row["sha256"] = sha(out / "submission.json")
    save(out / "receipt.json", row)
    print(row)


def reconcile():
    from compare import arms_for, evaluate, summarize

    if read(PLAN) != protocol():
        raise ValueError("Protocol changed")
    rows = read(OUT / "new_seal.json")
    expected = [
        (l, s, a)
        for l, ids in read(PLAN)["samples"].items()
        for s in ids
        for a in arms_for(l)
    ]
    if [(r["level"], r["seed"], r["arm"]) for r in rows] != expected:
        raise ValueError("Incomplete check")
    for i, r in enumerate(rows):
        if (r["level"], r["arm"]) != ("L2", "baseline"):
            continue
        d = BASE / "L2" / str(r["seed"])
        log = BASE / f"L2_{r['seed']}_baseline.log"
        if (
            r["status"] != 1
            or "ValueError: Incomplete or unexpected acquisition schedule"
            not in log.read_text()
        ):
            raise ValueError("Not a metadata error")
        fixed = read(d / "legacy_view/receipt.json")
        for key in ("seed", "level", "arm", "observed", "measurements_sha256"):
            if fixed[key] != r[key]:
                raise ValueError("Changed case")
        rows[i] = fixed
    seal = OUT / "paired_seal.json"
    if seal.exists() and read(seal) != rows:
        raise ValueError("Changed paired results")
    save(seal, rows)
    titan_l1.setup()
    for r in rows:
        d = BASE / r["level"] / str(r["seed"])
        if r["converged"]:
            path = d / r.get("directory", r["arm"]) / "submission.json"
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
        print(
            r["level"],
            r["seed"],
            r["arm"],
            r.get("score"),
            r.get("coverage"),
            r.get("c3"),
        )
    summary = {
        l: {
            a: summarize([r for r in rows if r["level"] == l and r["arm"] == a])
            for a in arms_for(l)
        }
        for l in ("L3", "L2")
    }
    save(
        OUT / "paired_results.json",
        {
            "scope": "Same L2 measurements and original solver. Only legacy isolate flag supplied in memory. Raw harness failures preserved in new_seal.json.",
            "summary": summary,
            "rows": rows,
        },
    )
    print(summary)


if __name__ == "__main__":
    if sys.argv[1] == "score":
        reconcile()
    else:
        replay(int(sys.argv[1]))
