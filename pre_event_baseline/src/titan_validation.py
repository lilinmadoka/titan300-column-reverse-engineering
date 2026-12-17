"""Frozen practice cohorts. Assess acquisition prefixes without looking at later frames."""

import hashlib
import json
from pathlib import Path

import numpy as np

import titan_extended as l2
import titan_l1 as l1
import titan_policy as policy

L1 = (96, 188, 276, 364, 452, 540, 628, 804, 892, 980)
L2 = (117, 293, 469, 645, 821)
BUDGETS = (16, 20, 24, 28, 40, 51, 59)
HASHES = {
    "titan_l1.py": "8c78b3b2de0c776a6c1e2a13b17ac13edb8c576b33789eb4a77dd5751e933138",
    "titan_extended.py": "b586cdafc879101d727562a0b2997e5503c50bc50b300f40acd514f4a32d9d6f",
    "titan_policy.py": "1bb83708449f71a1f4ec9a6dfc982ad04c8706b85a3717668301d84a3eefe06a",
}


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False))
    tmp.replace(path)


def order():
    model = l1.Projection()
    j = policy.candidate_jac(model, np.zeros(len(model.keys)))
    return policy.greedy(j, [], len(l1.design()))


def freeze(out):
    for name, digest in HASHES.items():
        if (
            hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            != digest
        ):
            raise ValueError(f"Solver changed since protocol was fixed: {name}")
    ids = order()
    write(
        out / "protocol.json",
        {
            "L1": L1,
            "L2": L2,
            "budgets": BUDGETS,
            "hashes": HASHES,
            "indices": ids,
            "random16": "First 16 of default_rng(5010+seed).choice(59,28,replace=False)",
            "primary": "Paired 16-frame prefix vs fresh random 16. Paired L2 isolated vs original.",
            "secondary": "Seven nested budgets on one 59-frame sequence. Legacy compact 51 replayed on same bank.",
        },
    )
    return ids


def acquire(col, ids):
    state = col.state()
    if state["level"] != "L1" or state["acquisitions"] != 0:
        raise ValueError("Expected a fresh L1 column")
    limit = col.info().get("budget") if hasattr(col, "info") else None
    if limit is not None and limit < len(ids):
        raise ValueError("Insufficient budget")
    plan = l1.design()
    rows = []
    try:
        for i in ids:
            st = plan[i]
            col.reset()
            col.set_specimen(False)
            for n, v in zip(l1.LENSES, st["lenses"]):
                col.set_lens(n, v)
            col.set_deflector(st["coil"], st["drive"], 0.0)
            rows.append(st | l1.centroid(col.acquire(exposure_s=0.00015, binning=2)))
    finally:
        col.reset()
    return {
        "seed": state["seed"],
        "start": 0,
        "indices": ids,
        "rows": rows,
        "acquisitions": col.state()["acquisitions"],
    }


def verify(rec, seed, ids):
    plan = l1.design()
    if (
        rec["seed"] != seed
        or rec["indices"] != ids
        or rec["start"] != 0
        or rec["acquisitions"] != len(ids)
        or len(rec["rows"]) != len(ids)
        or any(
            any(row[k] != v for k, v in plan[i].items())
            for i, row in zip(ids, rec["rows"])
        )
    ):
        raise ValueError("Unexpected seed, count or commands")


def fit_l1(root, seed, ids, team):
    folder = root / "L1" / str(seed)
    bank = json.loads((folder / "design/measurements.json").read_text())
    rnd = json.loads((folder / "random16/measurements.json").read_text())
    verify(bank, seed, ids)
    verify(rnd, seed, policy.random_all(seed)[:16])
    model = l1.Projection()
    plan = l1.design()
    compact = [plan.index(st) for st in l1.design(True)]
    sets = {str(n): ids[:n] for n in BUDGETS}
    sets["compact51"] = compact
    sets["random16"] = rnd["indices"]
    for name, selected in sets.items():
        rec = rnd if name == "random16" else bank
        rows = [rec["rows"][rec["indices"].index(i)] for i in selected]
        sub, fit = model.fit(rows)
        sub.update(seed=seed, level="L1", acquisitions=rec["acquisitions"], team=team)
        write(folder / name / "submission.json", sub)
        write(
            folder / name / "fit.json", fit | {"indices": selected, "used": len(rows)}
        )
    for name in sets:
        score = l1.evaluate(folder / name)
        print(seed, name, round(score["total"], 5), flush=True)


def fit_l2(root, seed, arm, team):
    folder = root / "L2" / str(seed) / arm
    rec = json.loads((folder / "measurements.json").read_text())
    if (
        rec["seed"] != seed
        or rec["level"] != "L2"
        or rec["isolate"] != (arm == "isolated")
    ):
        raise ValueError("Mismatched L2 record")
    l2.solve(rec, folder, team)
    print(seed, arm, l2.evaluate(folder), flush=True)


def run(out, team, source=None):
    from mlm3.column_oracle import ColumnOracle

    ids = freeze(out)
    for seed in L1:
        for name, selected in [
            ("design", ids),
            ("random16", policy.random_all(seed)[:16]),
        ]:
            rel = Path("L1") / str(seed) / name / "measurements.json"
            rec = (
                json.loads((source / rel).read_text())
                if source
                else acquire(ColumnOracle("L1", seed), selected)
            )
            verify(rec, seed, selected)
            write(out / rel, rec)
        fit_l1(out, seed, ids, team)
    for seed in L2:
        for arm in ("original", "isolated"):
            folder = Path("L2") / str(seed) / arm
            if source:
                write(
                    out / folder / "measurements.json",
                    json.loads((source / folder / "measurements.json").read_text()),
                )
            else:
                l2.collect(ColumnOracle("L2", seed), out / folder, arm == "isolated")
            fit_l2(out, seed, arm, team)
    redraw(out)


def ablate(source, out, seeds=(131, 257, 389), team="Solo"):
    """Refit practice L3 after removing observations. Cost remains all 96 acquisitions."""
    for seed in seeds:
        folder = source / "L3" / str(seed)
        rec = json.loads((folder / "measurements.json").read_text())
        if (
            rec["level"] != "L3"
            or rec["seed"] != seed
            or not 0 <= seed < 1000
            or rec["acquisitions"] != 96
            or len(rec["rows"]) != 96
        ):
            raise ValueError("Expected 96 L3 practice frames")
        for name in ("centroids", "descending"):
            path = out / "L3" / str(seed) / name
            keep = [
                i
                for i, r in enumerate(rec["rows"])
                if (r["drive"] != 0 if name == "centroids" else not r["up"])
            ]
            sub, fit = l2.ColumnModel("L3").fit([rec["rows"][i] for i in keep])
            sub.update(team=team, level="L3", seed=seed, acquisitions=96)
            write(path / "submission.json", sub)
            write(path / "fit.json", fit | {"indices": keep, "used": len(keep)})
            print(seed, name, l2.evaluate(path), flush=True)
        base = json.loads((folder / "practice.json").read_text())
        write(
            out / "L3" / str(seed) / "full.json",
            {k: base[k] for k in ("total", "accuracy", "interval", "coverage")},
        )


def redraw(root, seeds=L1):
    """Secondary control, five draws from each bank. Never pool as 50 columns."""
    import tempfile

    model = l1.Projection()
    for seed in seeds:
        folder = root / "L1" / str(seed)
        bank = json.loads((folder / "design/measurements.json").read_text())
        verify(bank, seed, json.loads((root / "protocol.json").read_text())["indices"])
        runs = []
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(1, 6):
                draw_seed = 10000 * i + 5010 + seed
                selected = (
                    np.random.default_rng(draw_seed)
                    .choice(59, 16, replace=False)
                    .tolist()
                )
                rows = [bank["rows"][bank["indices"].index(k)] for k in selected]
                sub, diag = model.fit(rows)
                sub.update(seed=seed, level="L1", team="Solo", acquisitions=59)
                write(Path(tmp) / "submission.json", sub)
                result = l1.evaluate(Path(tmp))
                runs.append(
                    {
                        "rng": draw_seed,
                        "indices": selected,
                        "converged": diag["converged"],
                        **result,
                    }
                )
        write(folder / "redraw.json", runs)
        print(seed, [round(v["total"], 4) for v in runs], flush=True)
