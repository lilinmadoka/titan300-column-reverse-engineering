"""Seal both development arms before invoking the upstream practice scorer."""

import sys
from statistics import mean

from collect_dev import ROOT, titan_l1

sys.path.insert(0, str(ROOT / "tools/holdout80"))
from score_batch import evaluate, read, save, sha

import titan_blind
import titan_reliable as rel

OUT = ROOT / "outputs/reliability"
DEV = ROOT / "runs/reliability/dev"


def arms_for(level):
    return (
        ("baseline", "candidate", "weighted")
        if level == "L2"
        else ("baseline", "candidate")
    )


def freeze(level):
    ids = read(ROOT / "outputs/pre_event/protocol.json")["development"]
    blocked = read(ROOT / "outputs/holdout80/protocol.json")["samples"]
    if len(set(ids)) != 4 or not set(ids).isdisjoint(
        s for group in blocked.values() for s in group
    ):
        raise ValueError("Development split changed")
    schema = rel.Model(level).m.hidden_parameters()
    rows = []
    for seed in ids:
        d = DEV / level / str(seed)
        rec = read(d / "measurements.json")
        schedule = rel.plan(level)
        count = len(schedule)
        if (rec["seed"], rec["level"], rec["acquisitions"]) != (seed, level, count) or [
            {k: r[k] for k in ("coil", "drive", "settings", "up")} for r in rec["rows"]
        ] != schedule:
            raise ValueError("Bad record")
        for arm in arms_for(level):
            directory = d / arm
            fit = read(directory / "fit.json")
            stages = fit.get("stages") or read(directory / "stages.json")
            if (
                bool(stages[-1]["status"] > 0) != fit["converged"]
                or sum(s["nfev"] for s in stages) != fit["nfev"]
            ):
                raise ValueError("Inconsistent termination status")
            row = {
                "level": level,
                "seed": seed,
                "arm": arm,
                "frames": count,
                "measurements_sha256": sha(d / "measurements.json"),
                "fit_sha256": sha(directory / "fit.json"),
                "converged": fit["converged"],
                "rank": fit["measured_rank"],
                "bound_hits": fit["bound_hits"],
                "stages": [{k: v for k, v in s.items() if k != "x"} for s in stages],
                "max_current_residual": fit.get("max_current_residual"),
                "initialization": fit.get("initialization"),
            }
            if fit["converged"]:
                p = directory / "submission.json"
                titan_blind.validate(
                    read(p),
                    {
                        "seed": seed,
                        "level": level,
                        "budget": count,
                        "acquisitions": count,
                    },
                    schema,
                    count,
                )
                row["sha256"] = sha(p)
            elif arm != "baseline" and (directory / "submission.json").exists():
                raise ValueError("Failed candidate released")
            rows.append(row)
    seal = OUT / f"{level}_seal.json"
    if seal.exists() and read(seal) != rows:
        raise ValueError("Development seal changed")
    save(seal, rows)
    return rows


def summarize(rows):
    passed = [r for r in rows if r["converged"]]
    result = {
        "successful": len(passed),
        "cases": len(rows),
        "failure_zero": mean(r.get("score", 0.0) for r in rows),
    }
    if passed:
        result.update(
            {
                k: mean(r[k] for r in passed)
                for k in ("score", "accuracy", "interval", "coverage")
            }
        )
        result["min_score"] = min(r["score"] for r in passed)
        result["c3_mean_absolute_error_over_prior"] = mean(
            r["c3"]["absolute_error_over_prior"] for r in passed
        )
        result["c3_covered"] = sum(r["c3"]["covered"] for r in passed)
    return result


def compare(level):
    rows = freeze(level)
    for r in rows:
        if r["converged"]:
            path = DEV / level / str(r["seed"]) / r["arm"] / "submission.json"
            if sha(path) != r["sha256"]:
                raise ValueError("Prediction changed")
            metrics, parameters = evaluate(path)
            r.update(
                metrics,
                c3=parameters["c3_lens.z_mm"],
                missed=[k for k, v in parameters.items() if not v["covered"]],
            )
        print(r["seed"], r["arm"], r.get("score"), r.get("coverage"), r.get("c3"))
    arms = {
        arm: summarize([r for r in rows if r["arm"] == arm]) for arm in arms_for(level)
    }
    print(arms)
    save(
        OUT / f"{level}_results.json",
        {"scope": "Public practice development only", "summary": arms, "rows": rows},
    )


if __name__ == "__main__":
    titan_l1.setup()
    for level in sys.argv[1:]:
        if level not in ("L2", "L3"):
            raise ValueError("Unknown level")
        compare(level)
