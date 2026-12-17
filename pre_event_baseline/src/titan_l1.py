"""L1 projection-column inversion from specimen-out camera images.

The acquisition function accepts either the public ColumnClient or a local
practice instrument. The inverse model never receives an instrument or seed.
"""

import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

ROOT = Path(__file__).resolve().parents[1]
LENSES = (
    "diffraction_lens",
    "intermediate_lens",
    "projector_lens_1",
    "projector_lens_2",
)
COILS = ("image_deflector_upper", "image_deflector_lower")
ANCHOR = "beam_deflector_lower"
REFERENCE = "beam_deflector_upper"


def setup(root=ROOT / "external" / "verified"):
    os.environ["EDMORE"] = str(root / "EDMORE")
    sys.path.insert(0, str(root / "MLM3_Challenges"))
    from mlm3 import edmore

    edmore.setup()


def design(compact=False):
    # Zero-field references separate coil rotation from magnetic lens rotation.
    settings = [(0.0,) * 4]
    for v in (0.38, 0.66, 0.88):
        settings.extend(tuple(v if j == i else 0.0 for j in range(4)) for i in range(4))
    settings.extend(
        [
            (0.55, 0.55, 0.0, 0.0),
            (0.0, 0.50, 0.55, 0.0),
            (0.0, 0.0, 0.5, 0.55),
            (0.45, 0.0, 0.0, 0.55),
        ]
    )
    primary = [
        {"lenses": list(s), "coil": c, "drive": 8.0 if c == ANCHOR else 4.0}
        for s in settings
        for c in (*COILS, ANCHOR)
    ]
    if compact:
        primary = [
            r
            for r in primary
            if not (r["coil"] == ANCHOR and tuple(r["lenses"]) in settings[1:9])
        ]
    return primary + [
        {"lenses": list(s), "coil": REFERENCE, "drive": 1.3} for s in settings[1:9]
    ]


def centroid(shot):
    """Return position and estimated centroid error in micrometres."""
    image = np.asarray(shot["image"])
    pitch = shot["pixel_size_m"] * 1e6
    count = int(image.sum())
    if count < 5000:
        raise ValueError("Insufficient beam on camera")
    xy, err = [], []
    for axis, sign in [(0, 1), (1, -1)]:
        p = image.sum(axis=axis) / count
        if p[:2].sum() + p[-2:].sum() > 1e-4:
            raise ValueError("Clipped beam")
        x = sign * pitch * (np.arange(len(p)) + 0.5 - len(p) / 2)
        mu = float(p @ x)
        xy.append(mu)
        # Include subpixel and central-ray approximation error.
        err.append(
            float(np.sqrt(p @ ((x - mu) ** 2) / count + 0.12**2 + (0.00035 * mu) ** 2))
        )
    return {"xy_um": xy, "sigma_um": err, "counts": count}


def acquire(col, compact=False):
    state = col.state()
    if state["level"] != "L1":
        raise ValueError("Expected Titan L1")
    if hasattr(col, "info"):
        budget = col.info().get("budget")
        if budget is not None and state["acquisitions"] + len(design(compact)) > budget:
            raise ValueError("Insufficient remaining acquisitions")
    rows = []
    try:
        for st in design(compact):
            col.reset()
            col.set_specimen(False)
            for lens, v in zip(LENSES, st["lenses"]):
                col.set_lens(lens, v)
            col.set_deflector(st["coil"], st["drive"], 0.0)
            shot = col.acquire(exposure_s=0.00015, binning=2)
            try:
                rows.append(st | centroid(shot))
            except ValueError as error:
                rows.append(st | {"rejected": str(error)})
    finally:
        col.reset()
    return {
        "seed": state["seed"],
        "acquisitions": col.state()["acquisitions"],
        "start": state["acquisitions"],
        "rows": rows,
    }


class Projection:
    """Central ray in an independent, public nominal model (no hidden column)."""

    def __init__(self):
        from emtwin.RaySim import Rays
        from mlm3.column_oracle.identifiability import CAMERA, NominalModel
        from mlm3.column_oracle.score import prior_sigma

        self.m = NominalModel("L1")
        self.keys = sorted(self.m.base)
        self.base = np.array([self.m.base[k] for k in self.keys])
        self.prior = np.array(
            [prior_sigma(k, self.m.public_nominal[n]) for n, k in self.keys]
        )
        self.ray = Rays(
            self.m.scope.source.z,
            np.zeros((1, 4)),
            np.zeros(1),
            np.ones(1),
            np.zeros((1, 2)),
        )
        self.cam = self.m.scope.detector(CAMERA).z

    def predict(self, x, rows):
        m = self.m
        m.set_params(dict(zip(self.keys, self.base + self.prior * x)))
        result = []
        for row in rows:
            for key, v in zip(LENSES, row["lenses"]):
                m.set_lens(key, v)
            for key in (*COILS, ANCHOR, REFERENCE):
                m.set_deflector(key, row["drive"] if row["coil"] == key else 0.0, 0.0)
            m._apply_commands()
            tr = m.rs.trace(self.ray, planes=[(self.cam, "cam")], apertures=False)
            result.append(tr.at("cam")[0][0, :2] * 1e6)
        return np.array(result)

    def estimates(self, x, std):
        out = {}
        for (n, k), v, s in zip(
            self.keys, self.base + x * self.prior, std * self.prior
        ):
            out.setdefault(n, {})[k] = [float(v), float(s)]
        return out

    def sensitivity(self, x, rows, err):
        # A fixed step in prior units avoids amplifying tracing tolerances.
        h = 0.001
        J = np.zeros((len(rows), 2, len(x)))
        for i, (name, _) in enumerate(self.keys):
            active = np.array(
                [
                    bool(r["lenses"][LENSES.index(name)])
                    if name in LENSES
                    else name == r["coil"]
                    for r in rows
                ]
            )
            delta = np.eye(len(x))[i] * h
            sub = [row for row, use in zip(rows, active) if use]
            if sub:
                J[active, :, i] = (
                    self.predict(x + delta, sub) - self.predict(x - delta, sub)
                ) / (2 * h * err[active])
        return J

    def fit(self, data):
        rows = [r for r in data if "xy_um" in r]
        if len(rows) < 16 or not set(COILS).issubset(r["coil"] for r in rows):
            raise ValueError("Insufficient valid coil measurements")
        y = np.array([r["xy_um"] for r in rows])
        err = np.array([r["sigma_um"] for r in rows])

        def fun(x):
            return np.r_[((self.predict(x, rows) - y) / err).ravel(), x]

        def jac(x):
            J = self.sensitivity(x, rows, err)
            return np.vstack([J.reshape(-1, len(x)), np.eye(len(x))])

        opt = least_squares(
            fun,
            np.zeros(len(self.keys)),
            jac=jac,
            bounds=(-2.5, 2.5),
            max_nfev=60,
            ftol=1e-5,
            xtol=1e-5,
        )
        first = opt
        # A narrow beam and pixel binning can bias a centroid. Bound the
        # influence of extreme residuals after a global quadratic warm start.
        robust = bool(np.max(np.abs(opt.fun[: y.size])) > 4.0)
        if robust:
            opt = least_squares(
                fun,
                first.x,
                jac=jac,
                bounds=(-2.5, 2.5),
                loss="soft_l1",
                f_scale=1.5,
                max_nfev=40,
                ftol=1e-5,
                xtol=1e-5,
            )
        cov = np.linalg.inv(opt.jac.T @ opt.jac)
        std = np.sqrt(np.diag(cov))
        rms = float(np.sqrt(np.mean(opt.fun[: y.size] ** 2)))
        ids = {
            f"{n}.{k}": "well" if v < 0.1 else "coarse" if v < 0.5 else "not"
            for (n, k), v in zip(self.keys, std)
        }
        return {
            "estimates": self.estimates(opt.x, 1.6 * std),
            "identifiability": ids,
        }, {
            "nfev": opt.nfev + (first.nfev if robust else 0),
            "converged": opt.success,
            "weighted_rms": rms,
            "robust_refit": robust,
            "uncertainty_factor": 1.6,
            "predicted_um": self.predict(opt.x, rows).tolist(),
        }


def solve(rec, out, team="Solo", ablate=False):
    """Save all predictions before any practice labels are requested."""
    import json

    out.mkdir(parents=True, exist_ok=True)
    model = Projection()
    rows = rec["rows"]
    if ablate == "swap":
        # Keep the lens schedule and frame count of the 51-frame arm.
        reference_settings = [r["lenses"] for r in rows if r["coil"] == REFERENCE]
        rows = [
            r
            for r in rows
            if not (r["coil"] == ANCHOR and r["lenses"] in reference_settings)
        ]
    elif ablate:
        rows = [r for r in rows if r["coil"] != REFERENCE]
    sub, diag = model.fit(rows)
    sub.update(
        team=team, level="L1", seed=rec["seed"], acquisitions=rec["acquisitions"]
    )
    diag.update(
        used=sum("xy_um" in r for r in rows),
        rejected=sum("rejected" in r for r in rows),
    )
    for name, obj in [("submission", sub), ("measurements", rec), ("fit", diag)]:
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False))
    return sub, diag


def evaluate(out):
    """Practice-only post-hoc evaluator. Never used by the remote solve command."""
    import json

    from mlm3.column_oracle import ColumnOracle
    from mlm3.column_oracle.score import score

    sub = json.loads((out / "submission.json").read_text())
    if not 0 <= sub["seed"] < 1000:
        raise ValueError("Practice seeds only")
    oracle = ColumnOracle("L1", sub["seed"])
    truth, nom = oracle.truth(), oracle.nominal()
    res = score(sub, truth, nom)
    baseline = {"estimates": {}}
    covered = []
    for row in res["rows"]:
        n, k = row["parameter"].split(".")
        baseline["estimates"].setdefault(n, {})[k] = [nom[n][k], row["prior_sigma"]]
        row["sigma"] = sub["estimates"][n][k][1]
        covered.append(abs(row["error"]) <= 2 * row["sigma"])
    res.update(
        nominal=score(baseline, truth, nom)["total"], coverage=float(np.mean(covered))
    )
    (out / "practice.json").write_text(json.dumps(res, indent=2, allow_nan=False))
    return {k: v for k, v in res.items() if k != "rows"}


DEV = (3, 11, 23)
HOLDOUT = (104, 212, 352, 499, 753, 807)


def benchmark(out, seeds, team="Solo", replay=None, ablate=True, compact=False):
    import json

    from mlm3.column_oracle import ColumnOracle

    summary = []
    for seed in seeds:
        if not 0 <= seed < 1000:
            raise ValueError("Practice seeds only")
        folder = out / str(seed)
        rec = (
            json.loads((replay / str(seed) / "measurements.json").read_text())
            if replay
            else acquire(ColumnOracle("L1", seed), compact)
        )
        if rec["seed"] != seed or [
            {k: r[k] for k in ("lenses", "coil", "drive")} for r in rec["rows"]
        ] != design(compact):
            raise ValueError("Unexpected measurement record")
        _, diag = solve(rec, folder, team)
        if ablate:
            solve(rec, folder / "without_reference", team, ablate=True)
            solve(rec, folder / "swap", team, ablate="swap")
        row = dict(
            seed=seed,
            group="holdout"
            if seed in HOLDOUT
            else "development"
            if seed in DEV
            else "practice",
            acquisitions=rec["acquisitions"],
            used=diag["used"],
            converged=diag["converged"],
            weighted_rms=diag["weighted_rms"],
            robust=diag["robust_refit"],
            **evaluate(folder),
        )
        if ablate:
            row["without_reference"] = evaluate(folder / "without_reference")["total"]
            row["swap"] = evaluate(folder / "swap")["total"]
        summary.append(row)
        print(row, flush=True)
        (out / "scores.json").write_text(json.dumps(summary, indent=2))
    return summary
