"""Build a self-contained practice report, with paired uncertainty at the column level."""

import csv
import json
import math
import random
import statistics as stats
from pathlib import Path


def read(p):
    return json.loads(p.read_text())


def paired(values):
    """Descriptive paired bootstrap over whole columns, including losses."""
    rng = random.Random(20261212)
    n = len(values)
    samples = sorted(sum(rng.choices(values, k=n)) / n for _ in range(10000))
    return {
        "n": n,
        "wins": sum(x > 0 for x in values),
        "delta": stats.mean(values),
        "median": stats.median(values),
        "interval": [samples[249], samples[9749]],
        "worst": min(values),
        "best": max(values),
    }


def inspect(folder, seed, used, cost, level):
    score = read(folder / "practice.json")
    sub = read(folder / "submission.json")
    fit = read(folder / "fit.json")
    rows = score["rows"]
    n = {"L1": 18, "L2": 33, "L3": 52}[level]
    if (
        sub["seed"] != seed
        or sub["level"] != level
        or sub["acquisitions"] != cost
        or len(rows) != n
        or not fit["converged"]
        or fit.get("used", fit.get("valid_centroids")) != used
    ):
        raise ValueError(f"Incomplete run {folder}")
    coverage = sum(abs(r["error"]) <= 2 * r["sigma"] for r in rows) / n
    if not (
        math.isclose(coverage, score["coverage"])
        and math.isclose(
            score["total"], 0.6 * score["accuracy"] + 0.4 * score["interval"]
        )
    ):
        raise ValueError(f"Inconsistent score in {folder}")
    result = {k: score[k] for k in ("total", "coverage", "accuracy", "interval")}
    if level == "L2":
        for k in ("half_width_mm", "gain"):
            r = next(r for r in rows if r["parameter"] == "mini_condenser." + k)
            result[k] = abs(r["error"] / r["sigma"])
    return result


def aggregate(root):
    protocol = read(root / "protocol.json")
    budgets = protocol["budgets"]
    raw = {}
    for level, seeds in [
        ("L1", protocol["L1"]),
        ("L2", protocol["L2"]),
        ("L3", [131, 257, 389]),
    ]:
        group = {}
        for seed in seeds:
            folder = root / level / str(seed)
            if level == "L1":
                arms = {str(n): (n, 59) for n in budgets}
                arms.update(random16=(16, 16), compact51=(51, 59))
                for n in budgets:
                    if (
                        read(folder / str(n) / "fit.json")["indices"]
                        != protocol["indices"][:n]
                    ):
                        raise ValueError("Unexpected prefix")
            elif level == "L2":
                arms = {"original": (75, 75), "isolated": (75, 75)}
            else:
                arms = {"centroids": (79, 96), "descending": (86, 96)}
            result = {
                k: inspect(folder / k, seed, *sizes, level) for k, sizes in arms.items()
            }
            if level == "L1":
                draws = read(folder / "redraw.json")
                if len(draws) != 5 or any(
                    not r["converged"] or len(set(r["indices"])) != 16 for r in draws
                ):
                    raise ValueError(f"Invalid secondary control on {seed}")
                result["redraw"] = {
                    k: stats.mean(r[k] for r in draws)
                    for k in ("total", "accuracy", "interval", "coverage")
                }
            if level == "L3":
                result["full"] = read(folder / "full.json")
            group[str(seed)] = result
        raw[level] = group
    summary = {}
    for level, group in raw.items():
        means = {}
        for arm in next(iter(group.values())):
            items = [g[arm] for g in group.values()]
            means[arm] = {key: stats.mean(r[key] for r in items) for key in items[0]}
            means[arm]["minimum"] = min(r["total"] for r in items)
        comparisons = {
            "L1": [
                ("16", "random16"),
                ("16", "redraw"),
                ("59", "16"),
                ("59", "compact51"),
                ("compact51", "51"),
            ],
            "L2": [("isolated", "original")],
            "L3": [("full", "centroids"), ("full", "descending")],
        }
        summary[level] = {
            "rows": group,
            "means": means,
            "pairs": {
                f"{a}-{b}": paired(
                    [g[a]["total"] - g[b]["total"] for g in group.values()]
                )
                for a, b in comparisons[level]
            },
        }
    return dict(budgets=budgets, **summary)


def render(root, out):
    report = aggregate(root)
    out.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report, indent=2, allow_nan=False)
    (out / "summary.json").write_text(payload)
    with (out / "scores.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "level",
                "seed",
                "arm",
                "frames_used",
                "acquisitions",
                "total",
                "accuracy",
                "interval",
                "coverage",
            ]
        )
        for level in ("L1", "L2", "L3"):
            for seed, arms in report[level]["rows"].items():
                for name, m in arms.items():
                    cost = {"L1": 16 if name == "random16" else 59, "L2": 75, "L3": 96}[
                        level
                    ]
                    used = (
                        int(name)
                        if name.isdigit()
                        else {
                            "compact51": 51,
                            "redraw": 16,
                            "centroids": 79,
                            "descending": 86,
                        }.get(name, cost)
                    )
                    writer.writerow(
                        [
                            level,
                            seed,
                            name,
                            used,
                            cost,
                            *[
                                m[k]
                                for k in ("total", "accuracy", "interval", "coverage")
                            ],
                        ]
                    )
    template = Path(__file__).with_name("titan_evidence.html").read_text()
    (out / "index.html").write_text(
        template.replace("__DATA__", payload.replace("<", r"\u003c"))
    )
