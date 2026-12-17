"""Offline report for the fixed practice cohorts. Only the standard library is needed."""

import json
from pathlib import Path
from statistics import mean, median

PAIRED = tuple(range(50, 851, 100))
ONLINE = (421, 716, 863)
CHECK = (131, 257, 389)


def read(folder, name):
    return json.loads((folder / (name + ".json")).read_text())


def compare(rows, arms):
    means = {a: mean(r[a] for r in rows) for a in arms}
    deltas = [r[arms[0]] - r[arms[1]] for r in rows]
    return {
        "rows": rows,
        "means": means,
        "delta": mean(deltas),
        "wins": sum(d > 0 for d in deltas),
        "median_delta": median(deltas),
        "minimum": {a: min(r[a] for r in rows) for a in arms},
    }


def live(folder, seeds, arms):
    rows = []
    for seed in seeds:
        row = {"seed": seed}
        for arm in arms:
            path = folder / str(seed) / arm
            rec = read(path, "measurements")
            n = 16 if arm in ("pilot", "random16") else 28
            if (
                rec["seed"] != seed
                or rec["acquisitions"] != n
                or len(rec["rows"]) != n
                or len(set(rec["indices"])) != n
                or not read(path, "fit")["converged"]
            ):
                raise ValueError(f"Invalid live run in {path}")
            row[arm] = read(path, "practice")["total"]
        rows.append(row)
    return compare(rows, arms)


def level_result(folder):
    results = []
    errors = {}
    for seed in (3, *CHECK):
        path = folder / str(seed)
        fit = read(path, "fit")
        sub = read(path, "submission")
        score = read(path, "practice")
        if (
            sub["seed"] != seed
            or not fit["converged"]
            or sub["acquisitions"] != fit["valid_centroids"] + fit["current_ratios"]
        ):
            raise ValueError(f"Incomplete run in {path}")
        params = score.pop("rows")
        results.append(
            dict(
                seed=seed,
                frames=sub["acquisitions"],
                parameters=len(params),
                bounds=fit["bound_hits"],
                **score,
            )
        )
        if seed != 3:
            for r in params:
                errors.setdefault(r["parameter"], []).append(r)
    stats = []
    for key, rows in errors.items():
        stats.append(
            {
                "parameter": key,
                "error": mean(abs(x["error"]) / x["prior_sigma"] for x in rows),
                "covered": sum(r["covered"] for r in rows),
                "mean_z": mean(abs(x["error"]) / x["sigma"] for x in rows),
                "sigma": mean(x["sigma"] / x["prior_sigma"] for x in rows),
            }
        )
    return {
        "rows": results,
        "means": {
            k: mean(r[k] for r in results[1:])
            for k in (
                "total",
                "accuracy",
                "interval",
                "coverage",
                "nominal",
                "centered",
            )
        },
        "parameters": sorted(stats, key=lambda r: r["error"], reverse=True),
    }


def summarize(source):
    policy = read(source / "L1", "policy")
    arms = ["pilot", "random16", "fixed", "adaptive", "random_tail", "random"]
    replay = compare(
        [
            dict(seed=r["seed"], **{k: r["arms"][k]["total"] for k in arms})
            for r in policy
        ],
        arms,
    )
    info = read(source / "L3" / "3", "information")
    for d in info.values():
        sig = d.pop("sigma_over_prior")
        d["resolved"] = sum(x < 0.5 for x in sig.values())
        d["hysteresis"] = sum(
            x < 0.5 for n, x in sig.items() if n.endswith(".hysteresis")
        )
    return {
        "paired": live(source / "paired", PAIRED, ["pilot", "random16"]),
        "online": live(source / "online", ONLINE, ["fixed", "adaptive", "pilot"]),
        "replay": replay,
        "information": info,
        "L2": level_result(source / "L2"),
        "isolated": level_result(source / "isolated"),
        "L3": level_result(source / "L3"),
    }


def render(source, out):
    data = summarize(source)
    out.mkdir(exist_ok=True, parents=True)
    text = json.dumps(data, indent=2, allow_nan=False)
    (out / "summary.json").write_text(text)
    template = Path(__file__).with_name("titan_results.html").read_text()
    (out / "index.html").write_text(
        template.replace("__DATA__", text.replace("<", r"\u003c"))
    )
