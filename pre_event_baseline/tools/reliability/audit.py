"""Read-only audit of paired records, reference files, receipts and practice scores."""

import hashlib
import json
import math
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/reliability"
RUN = ROOT / "runs/reliability"


def read(path):
    return json.loads(path.read_text())


def verify(path, digest):
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"File changed: {path}")


def require(ok, name):
    if not ok:
        raise ValueError(f"Mismatch in {name}")


def check_split():
    prior = read(ROOT / "outputs/pre_event/protocol.json")
    old = read(ROOT / "outputs/holdout80/protocol.json")
    plan = read(OUT / "new_plan.json")
    for p, h in plan["hashes"].items():
        verify(ROOT / p, h)
    groups = [
        prior[k]
        for k in ("excluded_archived_ids", "development", "held_out_L2", "held_out_L3")
    ]
    groups.extend(old["samples"].values())
    groups.extend(plan["samples"].values())
    all_ids = [i for group in groups for i in group]
    require(
        len(all_ids) == len(set(all_ids))
        and all(type(i) is int and 0 <= i < 1000 for i in all_ids),
        "split",
    )
    return prior["development"], plan["samples"]


def check_group(group, level, ids):
    stem = "paired" if group == "new" else level
    results = read(OUT / f"{stem}_results.json")
    sealed = [r for r in read(OUT / f"{stem}_seal.json") if r["level"] == level]
    rows = [r for r in results["rows"] if r["level"] == level]
    summary = results["summary"] if group == "dev" else results["summary"][level]
    arms = ["baseline", "candidate"] + (["weighted"] if level == "L2" else [])
    require(
        [(r["seed"], r["arm"]) for r in rows] == [(s, a) for s in ids for a in arms],
        "paired cases",
    )
    nparams, frames = (33, 75) if level == "L2" else (52, 96)
    for a, r in zip(sealed, rows, strict=True):
        require(all(r[k] == v for k, v in a.items()), "sealed fields")
        folder = RUN / group / level / str(r["seed"])
        d = folder / r.get("directory", r["arm"])
        if "measurements_sha256" in r:
            verify(folder / "measurements.json", r["measurements_sha256"])
        if "fit_sha256" in r:
            verify(d / "fit.json", r["fit_sha256"])
        if not r["converged"]:
            require("score" not in r and "sha256" not in r, "excluded failure")
            continue
        require(r["frames"] == frames and read(d / "fit.json")["converged"], "fit")
        if group == "new":
            require(read(d / "receipt.json")["sha256"] == r["sha256"], "receipt")
        verify(d / "submission.json", r["sha256"])
        sub = read(d / "submission.json")
        require(
            (sub["seed"], sub["level"], sub["acquisitions"])
            == (r["seed"], level, frames),
            "metadata",
        )
        require(
            len(sub["identifiability"]) == nparams
            and set(r["missed"]) <= set(sub["identifiability"]),
            "parameter list",
        )
        require(math.isclose(r["coverage"], 1 - len(r["missed"]) / nparams), "coverage")
        require(
            abs(0.6 * r["accuracy"] + 0.4 * r["interval"] - r["score"]) <= 0.00101,
            "score components",
        )
        require(
            bool(r["c3"]["covered"]) == ("c3_lens.z_mm" not in r["missed"]),
            "C3 coverage",
        )
    for arm in arms:
        batch = [r for r in rows if r["arm"] == arm]
        valid = [r for r in batch if r["converged"]]
        s = summary[arm]
        require(
            (s["cases"], s["successful"]) == (len(ids), len(valid)), "completion count"
        )
        require(
            math.isclose(s["failure_zero"], sum(r["score"] for r in valid) / len(ids)),
            "risk",
        )
        if valid:
            for key in ("score", "accuracy", "interval", "coverage"):
                require(math.isclose(s[key], mean(r[key] for r in valid)), key)
            require(
                math.isclose(
                    s["c3_mean_absolute_error_over_prior"],
                    mean(r["c3"]["absolute_error_over_prior"] for r in valid),
                ),
                "C3 error",
            )
        print(
            group,
            level,
            arm,
            len(valid),
            "/",
            len(ids),
            "mean with failures",
            round(s["failure_zero"], 5),
        )


if __name__ == "__main__":
    dev, new = check_split()
    for level in ("L3", "L2"):
        check_group("dev", level, dev)
        check_group("new", level, new[level])
