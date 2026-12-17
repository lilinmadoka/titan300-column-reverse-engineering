"""Candidate for local L2/L3 simulations. No scoring or seed access during fitting."""

import time

import numpy as np
from scipy.optimize import least_squares

import titan_extended as ext
from titan_validation import write


def plan(level):
    return ext.design(level, isolate=level == "L2")


def correct_c3(rows, reference):
    """Subtract the public nominal camera minus ray-model offset on C3 scans."""
    indices = {str(i) for i, r in enumerate(rows) if ext.C3 in r["settings"]}
    if set(reference) != indices:
        raise ValueError("Missing or extra C3 calibration")
    corrected = list(rows)
    for key, sample in reference.items():
        i = int(key)
        row = rows[i]
        if sample["settings"] != {
            k: row[k] for k in ("coil", "drive", "settings", "up")
        }:
            raise ValueError("Unexpected C3 setting")
        if "xy_um" not in row:
            continue
        offset = np.asarray(sample["offset"], dtype=float)
        nominal = np.asarray(sample["xy_um"], dtype=float)
        if (
            offset.shape != (2,)
            or nominal.shape != (2,)
            or not np.isfinite([offset, nominal]).all()
        ):
            raise ValueError("Invalid reference")
        # Propagate the nominal frame's pixel and centroid noise floor.
        floor = np.hypot(0.12, 0.00035 * nominal)
        corrected[i] = row | {
            "xy_um": (row["xy_um"] - offset).tolist(),
            "sigma_um": np.hypot(row["sigma_um"], floor).tolist(),
        }
    return corrected


def model_noise(rows, reference):
    """Optional L2 ablation: use other nominal discrepancies as noise, not shifts."""
    if set(reference) != {
        str(i) for i, r in enumerate(rows) if ext.C3 not in r["settings"]
    }:
        raise ValueError("Unexpected discrepancy reference")
    corrected = list(rows)
    for key, sample in reference.items():
        i = int(key)
        row = rows[i]
        if sample["settings"] != {
            k: row[k] for k in ("coil", "drive", "settings", "up")
        }:
            raise ValueError("Unexpected reference setting")
        offset = np.asarray(sample["offset"], dtype=float)
        if offset.shape != (2,) or not np.isfinite(offset).all():
            raise ValueError("Invalid discrepancy")
        if "xy_um" in row:
            corrected[i] = row | {
                "sigma_um": np.hypot(row["sigma_um"], offset).tolist()
            }
    return corrected


def collect(col, directory):
    start = col.state()
    level = start["level"]
    schedule = plan(level)
    budget = col.info().get("budget") if hasattr(col, "info") else None
    if start["acquisitions"] or (budget is not None and len(schedule) > budget):
        raise ValueError("Requires a fresh simulation with sufficient budget")
    directory.mkdir(parents=True, exist_ok=False)
    record = {"level": level, "seed": start["seed"], "acquisitions": 0, "rows": []}
    try:
        for row in schedule:
            record["rows"].append(ext.observe(col, row, level))
            state = col.state()
            if (state["level"], state["seed"], state["acquisitions"]) != (
                level,
                start["seed"],
                len(record["rows"]),
            ):
                raise ValueError("Unexpected simulation state")
            record["acquisitions"] = state["acquisitions"]
            write(directory / "measurements.json", record)
    finally:
        col.reset()
    return record


def optimize(fun, jac, bounds, solver=least_squares, initial_x=None):
    """Retry only a robust evaluation-limit stop, once, from its last iterate."""
    stages = []

    def run(x, budget, robust):
        extra = {"loss": "soft_l1", "f_scale": 2.0} if robust else {}
        start = time.monotonic()
        result = solver(
            fun,
            x,
            jac=jac,
            bounds=(-bounds, bounds),
            ftol=1e-5,
            xtol=1e-5,
            max_nfev=budget,
            **extra,
        )
        stages.append(
            {
                "loss": extra.get("loss", "linear"),
                "status": int(result.status),
                "message": result.message,
                "max_nfev": budget,
                "nfev": int(result.nfev),
                "cost": float(result.cost),
                "optimality": float(result.optimality),
                "seconds": time.monotonic() - start,
            }
        )
        return result

    initial = run(np.zeros_like(bounds) if initial_x is None else initial_x, 40, False)
    if initial.status < 0:
        return initial, stages
    fit = run(initial.x, 40, True)
    if (
        fit.status == 0
        and fit.nfev == 40
        and np.isfinite(fit.x).all()
        and np.isfinite(fit.cost)
    ):
        fit = run(fit.x, 120, True)
    return fit, stages


def current_start(predict, measured, bounds, indices):
    """Infer an upstream start away from sharp focusing peaks, then check all rows."""
    zero = np.zeros_like(bounds)
    base = predict(zero)
    safe = np.maximum(base, measured) < 1.4
    jac = np.column_stack(
        [(predict(zero + np.eye(len(zero))[i] * 0.001) - base) / 0.001 for i in indices]
    )
    a = jac[safe]
    delta = np.linalg.solve(
        a.T @ a + np.eye(len(indices)) * 0.02**2, a.T @ (measured - base)[safe]
    )
    step = zero.copy()
    step[indices] = delta
    candidates = {"nominal": zero}
    for scale in (0.5, 1.0, 1.5):
        candidates[str(scale)] = np.clip(step * scale, -bounds, bounds)
    errors = {
        k: float(np.linalg.norm((base if k == "nominal" else predict(v)) - measured))
        for k, v in candidates.items()
    }
    key = min(errors, key=errors.get)
    return candidates[key], {
        "selected": key,
        "log_current_l2": errors,
        "initial_rows": int(safe.sum()),
    }


class Model(ext.ColumnModel):
    def fit_candidate(self, rows):
        # Keep the residuals and central differences identical to the frozen twin.
        good = [r for r in rows if "xy_um" in r]
        upstream = [r for r in rows if r["drive"] == 0]
        xy = np.array([r["xy_um"] for r in good])
        # A finite illuminated spot is represented by one chief ray.
        noise = np.array([r["sigma_um"] for r in good])
        radii = np.array([r["radius_um"] for r in good])
        noise = np.hypot(noise, 0.0007 * radii[:, None])
        for i, r in enumerate(good):
            if r["coil"] == ext.GUN:
                noise[i] = np.hypot(
                    noise[i], 0.002 * max(radii[i], np.linalg.norm(xy[i]))
                )
        i0 = next(r["current"] for r in rows if not r["settings"])
        currents = np.log([r["current"] / i0 for r in upstream])
        # Relative current precision deliberately limited, including in simulation.
        sigma_i = 0.002

        def fun(x):
            p = self.predict(x, good)
            e = (p - xy) / noise
            if upstream:
                return np.r_[
                    e.ravel(), (self.log_current(x, upstream) - currents) / sigma_i, x
                ]
            return np.r_[e.ravel(), x]

        def jac(x):
            h = 0.001
            J = np.zeros((len(good), 2, self.size))
            K = np.zeros((len(upstream), self.size))
            for i, (n, k) in enumerate(self.keys):
                active = self.depends(good, n)
                d = np.eye(self.size)[i] * h
                subset = [r for r, b in zip(good, active) if b]
                if subset:
                    J[active, :, i] = (
                        self.predict(x + d, subset) - self.predict(x - d, subset)
                    ) / (2 * h * noise[active])
                if upstream and n in (ext.C1, ext.C2, "c2_aperture"):
                    K[:, i] = (
                        self.log_current(x + d, upstream)
                        - self.log_current(x - d, upstream)
                    ) / (2 * h * sigma_i)
            return np.vstack([J.reshape(-1, self.size), K, np.eye(self.size)])

        bounds = np.array([1.125 if k == "hysteresis" else 2.5 for n, k in self.keys])
        init, selection = None, None
        if upstream:
            indices = [
                i
                for i, (n, _) in enumerate(self.keys)
                if n in (ext.C1, ext.C2, "c2_aperture")
            ]
            init, selection = current_start(
                lambda x: self.log_current(x, upstream), currents, bounds, indices
            )
        result, stages = optimize(fun, jac, bounds, initial_x=init)
        sub, diag = self.report(result, result, good, upstream)
        diag.update(
            stages=stages,
            nfev=sum(s["nfev"] for s in stages),
            initialization=selection,
            max_current_residual=float(
                np.max(abs(result.fun[2 * len(good) : -self.size]))
            )
            if upstream
            else None,
            max_centroid_residual=float(np.max(abs(result.fun[: 2 * len(good)]))),
        )
        return sub, diag


def solve(record, out, schema, team="Solo", reference=None, discrepancy=None):
    from titan_blind import validate

    level = record["level"]
    schedule = plan(level)
    rows = record["rows"]
    if (
        record["acquisitions"] != len(schedule)
        or [{k: r[k] for k in ("coil", "drive", "settings", "up")} for r in rows]
        != schedule
    ):
        raise ValueError("Unexpected acquisition schedule")
    if level == "L2":
        if reference is None:
            raise ValueError("L2 needs a nominal calibration")
        rows = correct_c3(rows, reference)
        if discrepancy is not None:
            rows = model_noise(rows, discrepancy)
    out.mkdir(parents=True, exist_ok=False)
    sub, diag = Model(level).fit_candidate(rows)
    write(out / "fit.json", diag)
    if not diag["converged"]:
        raise RuntimeError("No converged solution")
    info = {"level": level, "seed": record["seed"], "acquisitions": len(rows)}
    sub.update(team=team, **info)
    validate(sub, info | {"budget": len(schedule)}, schema, len(schedule))
    write(out / "submission.json", sub)
    return sub
