"""Free-lens calibration designs for L2 and L3, with explicit hysteresis paths."""

import json
import time

import numpy as np
from scipy.optimize import least_squares

from titan_l1 import ANCHOR, COILS, LENSES, REFERENCE, centroid

C1, C2, C3, MINI, OBJ = (
    "c1_lens",
    "c2_lens",
    "c3_lens",
    "mini_condenser",
    "objective_lens",
)
GUN = "gun_deflector"
BEAM = (REFERENCE, ANCHOR)
ALL = (C1, C2, C3, MINI, OBJ, *LENSES)
DRIVES = (*COILS, *BEAM, GUN)


def design(level, isolate=False):
    if level not in ("L2", "L3"):
        raise ValueError("Expected L2 or L3")
    l3 = level == "L3"
    gun = 1.1 if l3 else 1.5
    rows = []

    def add(coil, d, settings, up=False):
        rows.append({"coil": coil, "drive": d, "settings": settings, "up": up})

    for c in DRIVES:
        add(c, gun if c == GUN else 5.0, {})
    for n in LENSES:
        for v in (0.38, 0.66, 0.88):
            for c in COILS:
                add(c, 4.0, {n: v})
            add(ANCHOR, 2.0, {n: v})
        add(REFERENCE, 2.0, {n: 0.66})
        add(GUN, gun, {n: 0.66})
        if l3:
            add(COILS[0], 4.0, {n: 0.88}, True)
    for v in (0.08, 0.14, 0.21):
        for c in BEAM:
            add(c, 4.0, {OBJ: v})
    for v in (0.7, 1.45, 1.9):
        for c in BEAM:
            add(c, 7.0, {MINI: v})
        add(GUN, gun, {MINI: v})
    for v in (0.35, 0.65, 0.95, 1.25, 1.55):
        add(GUN, gun, {C3: v})
    for n, v in [(C3, 1.3), (MINI, 1.6), (OBJ, 0.16)]:
        add(GUN if n == C3 else REFERENCE, gun if n == C3 else 4.0, {n: v}, True)
        add(GUN if n == C3 else REFERENCE, gun if n == C3 else 4.0, {n: v})
    if l3:
        # Isolate the upstream current response. All settings downstream of C2 are off.
        for i, j in [
            (0.25, 0),
            (0.43, 0),
            (0.72, 0),
            (0.9, 0),
            (1.1, 0),
            (1.32, 0),
            (1.55, 0),
            (0, 0.5),
            (0, 1.2),
            (0, 1.8),
            (0.37, 0.7),
            (0.55, 1.25),
            (0.84, 1.55),
            (1.25, 1.6),
        ]:
            add(GUN, 0.0, {C1: i, C2: j})
        for i, j in [(0.72, 0), (0, 1.8), (0.55, 1.25)]:
            add(GUN, 0.0, {C1: i, C2: j}, True)
    if isolate:
        if l3:
            raise ValueError("L3 already controls C1 and C2")
        for row in rows:
            if MINI in row["settings"] or OBJ in row["settings"]:
                row["settings"].update({C1: 0.0, C2: 0.0})
                if row["coil"] == GUN:
                    row["drive"] = 1.1
    return rows


def set_controls(col, level, row):
    col.reset()
    col.set_specimen(False)
    for n in ALL if level == "L3" or C1 in row["settings"] else ALL[2:]:
        v = row["settings"].get(n, 0.0)
        if v:
            col.set_lens(n, 0.0 if row["up"] else 2.0)
        col.set_lens(n, v)
    col.set_deflector(row["coil"], row["drive"], 0.0)


def observe(col, row, level):
    set_controls(col, level, row)
    shot = col.acquire(exposure_s=0.00015, binning=2)
    r = row | {"current": shot["beam_current_A"]}
    if row["drive"] == 0:
        return r
    try:
        feat = centroid(shot)
        a = shot["image"]
        pitch = shot["pixel_size_m"] * 1e6
        var = 0.0
        for ax, sign in [(0, 1), (1, -1)]:
            coord = (np.arange(len(a)) + 0.5 - len(a) / 2) * pitch
            var += (
                a.sum(axis=ax)
                @ ((coord - sign * feat["xy_um"][ax]) ** 2)
                / feat["counts"]
            )
        return (
            r | feat | {"radius_um": float(np.sqrt(max(1.0, 2 * (var - pitch**2 / 6))))}
        )
    except ValueError as exc:
        return r | {"rejected": str(exc)}


def collect(col, path, isolate=False):
    start = col.state()
    level = start["level"]
    if level not in ("L2", "L3") or start["acquisitions"] != 0:
        raise ValueError("Requires a fresh L2 or L3 simulation")
    plan = design(level, isolate)
    if hasattr(col, "info"):
        limit = col.info().get("budget")
        if limit is not None and len(plan) > limit:
            raise ValueError("Insufficient budget")
    path.mkdir(parents=True, exist_ok=True)
    rows = []
    t = time.perf_counter()
    try:
        for i, st in enumerate(plan):
            rows.append(observe(col, st, level))
            record = {
                "level": level,
                "isolate": isolate,
                "seed": start["seed"],
                "acquisitions": col.state()["acquisitions"],
                "rows": rows,
            }
            (path / "measurements.json").write_text(
                json.dumps(record, indent=2, allow_nan=False)
            )
            if i % 15 == 0:
                print(
                    level,
                    start["seed"],
                    i + 1,
                    round(time.perf_counter() - t, 2),
                    flush=True,
                )
    finally:
        col.reset()
    return record


class ColumnModel:
    """Nominal twin only. All fitted variables are expressed in prior units."""

    def __init__(self, level):
        from emtwin.RaySim import Rays
        from mlm3.column_oracle.identifiability import CAMERA, NominalModel
        from mlm3.column_oracle.score import prior_sigma

        self.level = level
        self.m = m = NominalModel(level)
        self.keys = sorted(m.base)
        self.prior = np.array([prior_sigma(k, m.nominal()[n]) for n, k in self.keys])
        self.center = np.array(
            [0.00275 if k == "hysteresis" else m.base[n, k] for n, k in self.keys]
        )
        self.axis = Rays(
            m.scope.source.z,
            np.zeros((1, 4)),
            np.zeros(1),
            np.ones(1),
            np.zeros((1, 2)),
        )
        self.cam = m.scope.detector(CAMERA).z
        self.ap = m.scope.element("c2_aperture")
        self.size = len(self.keys)

    def set_x(self, x):
        self.m.set_params(dict(zip(self.keys, self.center + x * self.prior)))

    def gun_bundle(self):
        # Axis cubature matches a uniform circular aperture and Gaussian
        # source up to their second moments. Integrate only on gun shots.
        from emtwin.RaySim import Rays

        m = self.m
        src = m.scope.source
        a, ref = m.rs._paraxial_map(src.z, self.ap.z)
        if not np.isfinite(a).all():
            # At high C3 the nominal paraxial stencil may lose rays.
            # Use the field-free approach to C2 for the launch map only.
            c3 = m.lens[C3]
            direction = m.lens_dir[C3]
            m.set_lens(C3, 0.0)
            m._apply_commands()
            a, ref = m.rs._paraxial_map(src.z, self.ap.z)
            # Restore the original approach direction as well as the excitation.
            if direction < 0:
                m.set_lens(C3, 2.0)
            m.set_lens(C3, c3)
            m._apply_commands()
        q = np.vstack([np.eye(4), -np.eye(4)])
        s = q[:, 2:] * 2 * src.virtual_source_size / 2.3548
        aperture = q[:, :2] * self.ap.params["diameter"] / 2
        tilt = np.linalg.solve(a[:2, 2:], (aperture - ref[:2] - s @ a[:2, :2].T).T).T
        return Rays(src.z, np.c_[s, tilt], np.zeros(8), np.ones(8), q[:, :2])

    def predict(self, x, rows):
        self.set_x(x)
        m = self.m
        result = []
        for row in rows:
            set_controls(m, self.level, row)
            m._apply_commands()
            ray = self.axis
            if row["coil"] == GUN:
                ray = self.gun_bundle()
            tr = m.rs.trace(ray, planes=[(self.cam, "camera")], apertures=False)
            result.append(tr.at("camera")[0][:, :2].mean(0) * 1e6)
        return np.array(result)

    def log_current(self, x, rows):
        # With all downstream lenses off, log(I/I_off) is a ratio of
        # source-to-aperture solid angles. No hidden model normalization.
        self.set_x(x)
        m = self.m
        data = []
        for row in [{"settings": {}, "drive": 0.0, "coil": GUN, "up": False}, *rows]:
            set_controls(m, self.level, row)
            m._apply_commands()
            a, _ = m.rs._paraxial_map(m.scope.source.z, self.ap.z)
            data.append(-np.linalg.slogdet(a[:2, 2:])[1])
        return np.array(data[1:]) - data[0]

    def depends(self, rows, n):
        if n in DRIVES:
            return np.array([r["coil"] == n for r in rows])
        if n == "c2_aperture":
            return np.array([r["coil"] == GUN for r in rows])
        return np.array([bool(r["settings"].get(n)) for r in rows])

    def fit(self, rows, robust=True, audit_only=False):
        good = [r for r in rows if "xy_um" in r]
        upstream = [r for r in rows if r["drive"] == 0]
        xy = np.array([r["xy_um"] for r in good])
        # A finite illuminated spot is represented by one chief ray.
        noise = np.array([r["sigma_um"] for r in good])
        radii = np.array([r["radius_um"] for r in good])
        noise = np.hypot(noise, 0.0007 * radii[:, None])
        for i, r in enumerate(good):
            if r["coil"] == GUN:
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
                if upstream and n in (C1, C2, "c2_aperture"):
                    K[:, i] = (
                        self.log_current(x + d, upstream)
                        - self.log_current(x - d, upstream)
                    ) / (2 * h * sigma_i)
            return np.vstack([J.reshape(-1, self.size), K, np.eye(self.size)])

        if audit_only:
            # Compare the same local linearization with subsets of the observations.
            j = jac(np.zeros(self.size))[: -self.size]
            directions = [r["up"] for r in good for _ in range(2)] + [
                r["up"] for r in upstream
            ]
            masks = {
                "full": np.ones(len(j), dtype=bool),
                "descending": ~np.array(directions),
                "centroids": np.arange(len(j)) < 2 * len(good),
            }
            audit = {}
            for name, keep in masks.items():
                a = j[keep]
                std = np.sqrt(np.diag(np.linalg.inv(a.T @ a + np.eye(self.size))))
                audit[name] = {
                    "rank": int(np.linalg.matrix_rank(a)),
                    "observations": len(a),
                    "sigma_over_prior": {
                        n + "." + k: float(s) for (n, k), s in zip(self.keys, std)
                    },
                }
            return audit
        bounds = np.array([1.125 if k == "hysteresis" else 2.5 for n, k in self.keys])
        kw = {
            "jac": jac,
            "bounds": (-bounds, bounds),
            "ftol": 1e-5,
            "xtol": 1e-5,
            "max_nfev": 40,
        }
        start = least_squares(fun, np.zeros(self.size), **kw)
        fit = start
        if robust:
            fit = least_squares(fun, start.x, loss="soft_l1", f_scale=2.0, **kw)
        return self.report(fit, start, good, upstream)

    def report(self, fit, start, good, upstream):
        info = fit.jac[: -self.size].T @ fit.jac[: -self.size]
        std = np.sqrt(np.diag(np.linalg.inv(info + np.eye(self.size))))
        values = self.center + self.prior * fit.x
        estimates, ids, ratios = {}, {}, {}
        for (n, k), v, p, s in zip(self.keys, values, self.prior, std):
            estimates.setdefault(n, {})[k] = [float(v), float(p * min(1.0, 1.6 * s))]
            ids[n + "." + k] = "well" if s < 0.1 else "coarse" if s < 0.5 else "not"
            ratios[n + "." + k] = float(s)
        return {"estimates": estimates, "identifiability": ids}, {
            "valid_centroids": len(good),
            "current_ratios": len(upstream),
            "sigma_over_prior": ratios,
            "converged": fit.success,
            "nfev": start.nfev + (fit.nfev if fit is not start else 0),
            "normalized_median_abs": float(np.median(abs(fit.fun[: -self.size]))),
            "bound_hits": [
                n + "." + k for (n, k), a in zip(self.keys, fit.active_mask) if a
            ],
            "measured_rank": int(np.linalg.matrix_rank(fit.jac[: -self.size])),
        }


def solve(record, out, team="Solo"):
    level = record["level"]
    expected = design(level, record.get("isolate", False))
    rows = record["rows"]
    if (
        len(rows) != record["acquisitions"]
        or [{k: r[k] for k in ("coil", "drive", "settings", "up")} for r in rows]
        != expected
    ):
        raise ValueError("Incomplete or unexpected acquisition schedule")
    sub, diag = ColumnModel(level).fit(rows)
    sub.update(
        team=team, level=level, seed=record["seed"], acquisitions=record["acquisitions"]
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, obj in [("submission", sub), ("fit", diag)]:
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False))
    return sub


def evaluate(path):
    """Exercise labels are opened only after the solver has written the submission."""
    from mlm3.column_oracle import ColumnOracle
    from mlm3.column_oracle.score import score

    sub = json.loads((path / "submission.json").read_text())
    level, seed = sub["level"], sub["seed"]
    if not 0 <= seed < 1000:
        raise ValueError("Practice only")
    o = ColumnOracle(level, seed)
    truth, nom = o.truth(), o.nominal()
    result = score(sub, truth, nom)
    base = {"estimates": {}}
    for r in result["rows"]:
        n, k = r["parameter"].split(".")
        r["sigma"] = sub["estimates"][n][k][1]
        r["covered"] = abs(r["error"]) <= 2 * r["sigma"]
        base["estimates"].setdefault(n, {})[k] = [nom[n].get(k, 0.0), r["prior_sigma"]]
    result.update(
        coverage=np.mean([r["covered"] for r in result["rows"]]),
        nominal=score(base, truth, nom)["total"],
    )
    for params in base["estimates"].values():
        if "hysteresis" in params:
            params["hysteresis"][0] = 0.00275
    result["centered"] = score(base, truth, nom)["total"]
    (path / "practice.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return {k: v for k, v in result.items() if k != "rows"}


def audit(record, path):
    model = ColumnModel(record["level"])
    info = model.fit(record["rows"], audit_only=True)
    (path / "information.json").write_text(json.dumps(info, indent=2, allow_nan=False))
    return info
