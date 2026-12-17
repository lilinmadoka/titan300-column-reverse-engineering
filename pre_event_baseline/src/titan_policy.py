"""Two-batch D-optimal design. Selection sees only the public plan and pilot rows."""

import json

import numpy as np

from titan_l1 import DEV, HOLDOUT, Projection, design, evaluate


def greedy(J, chosen, budget):
    """Rank-two determinant lemma, with a unit Gaussian precision in prior units."""
    idx = list(chosen)
    if (
        not len(idx) <= budget <= len(J)
        or len(set(idx)) != len(idx)
        or any(i < 0 or i >= len(J) for i in idx)
    ):
        raise ValueError("Invalid pilot indices or acquisition budget")
    info = np.eye(J.shape[2]) + np.einsum("aij,aik->jk", J[idx], J[idx])
    while len(idx) < budget:
        cov = np.linalg.inv(info)
        gains = np.linalg.slogdet(np.eye(2) + J @ cov @ J.transpose(0, 2, 1))[1]
        gains[idx] = -np.inf
        k = int(gains.argmax())
        idx.append(k)
        info += J[k].T @ J[k]
    return idx


def candidate_jac(model, x):
    plan = design()
    # Forecast uncertainty from predicted locations only. Never read the bank.
    err = np.hypot(0.25, 0.0005 * model.predict(x, plan))
    return model.sensitivity(x, plan, err)


def second_batch(model, pilot_ids, pilot_rows, budget):
    sub, diag = model.fit(pilot_rows)
    vals = [sub["estimates"][n][k][0] for n, k in model.keys]
    x = (vals - model.base) / model.prior
    return greedy(candidate_jac(model, x), pilot_ids, budget), diag["converged"]


def run(source, out, seeds=DEV + HOLDOUT, team="Solo"):
    model = Projection()
    plan = design()
    full = greedy(candidate_jac(model, np.zeros(len(model.keys))), [], len(plan))
    pilot = full[:16]
    summary = []
    for seed in seeds:
        bank = json.loads((source / str(seed) / "measurements.json").read_text())
        rows = bank["rows"]
        if (
            bank["seed"] != seed
            or len(rows) != len(plan)
            or any(any(r[k] != v for k, v in st.items()) for r, st in zip(rows, plan))
        ):
            raise ValueError("Bank differs from the public candidate list")
        adaptive, ok = second_batch(model, pilot, [rows[i] for i in pilot], 28)
        unused = sorted(set(full) - set(pilot))
        random = (
            pilot
            + np.random.default_rng(20261212 + seed)
            .choice(unused, 12, replace=False)
            .tolist()
        )
        result = {"seed": seed, "pilot_converged": bool(ok), "arms": {}}
        for name, ids in [
            ("fixed", full[:28]),
            ("adaptive", adaptive),
            ("random_tail", random),
            ("pilot", pilot),
            ("random", random_all(seed)),
            ("random16", random_all(seed)[:16]),
        ]:
            folder = out / str(seed) / name
            folder.mkdir(parents=True, exist_ok=True)
            sub, diag = model.fit([rows[i] for i in ids])
            sub.update(
                team=team, level="L1", seed=seed, acquisitions=bank["acquisitions"]
            )
            (folder / "submission.json").write_text(
                json.dumps(sub, indent=2, allow_nan=False)
            )
            result["arms"][name] = {
                "indices": ids,
                "used": len(ids),
                "converged": diag["converged"],
            }
        for name, arm in result["arms"].items():
            arm.update(evaluate(out / str(seed) / name))
        summary.append(result)
        print(
            seed,
            {k: round(v["total"], 4) for k, v in result["arms"].items()},
            flush=True,
        )
        (out / "policy.json").write_text(json.dumps(summary, indent=2))
    return summary


def random_all(seed):
    return (
        np.random.default_rng(5010 + seed)
        .choice(len(design()), 28, replace=False)
        .tolist()
    )


def online(col, out, team="Solo", adaptive=False, budget=28, randomized=False):
    from titan_l1 import LENSES, centroid, solve

    if (
        (adaptive and randomized)
        or budget not in (16, 28)
        or (budget == 16 and adaptive)
    ):
        raise ValueError("Use 16 or 28 frames, with adaptation at frame 17 only")
    initial = col.state()
    if initial["level"] != "L1" or initial["acquisitions"] != 0:
        raise ValueError("Expected fresh L1 practice column")
    if hasattr(col, "info"):
        limit = col.info().get("budget")
        if limit is not None and limit < budget:
            raise ValueError("Insufficient budget")
    model = Projection()
    plan = design()
    order = (
        random_all(initial["seed"])[:budget]
        if randomized
        else greedy(candidate_jac(model, np.zeros(len(model.keys))), [], budget)
    )
    rows = []
    try:
        for i in range(budget):
            if i == 16 and adaptive:
                proposed, ok = second_batch(model, order[:16], rows, 28)
                if ok:
                    order = proposed
            st = plan[order[i]]
            col.reset()
            col.set_specimen(False)
            for lens, v in zip(LENSES, st["lenses"]):
                col.set_lens(lens, v)
            col.set_deflector(st["coil"], st["drive"], 0.0)
            rows.append(st | centroid(col.acquire(exposure_s=0.00015, binning=2)))
    finally:
        col.reset()
    rec = {
        "seed": initial["seed"],
        "start": 0,
        "acquisitions": col.state()["acquisitions"],
        "rows": rows,
        "indices": order,
    }
    if rec["acquisitions"] != budget:
        raise ValueError("Unexpected acquisition count")
    return solve(rec, out, team)
