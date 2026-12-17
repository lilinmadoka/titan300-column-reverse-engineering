"""Self-contained L1 projection-column acquisition and solver.

Strictly blind: NEVER imports ColumnOracle, truth(), or score(). Supports both `mlm3` and
`tem_twin3` via oracle_compat, guards single-frame acquire() errors, and emits posterior-consistent
identifiability verdicts.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import oracle_compat as oc

LENSES = (
    "diffraction_lens",
    "intermediate_lens",
    "projector_lens_1",
    "projector_lens_2",
)
COILS = ("image_deflector_upper", "image_deflector_lower")
ANCHOR = "beam_deflector_lower"
REFERENCE = "beam_deflector_upper"


def design(compact: bool = False) -> list[dict]:
    """Zero-field references separate coil rotation from magnetic lens rotation."""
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


def centroid(shot: dict) -> dict:
    """Return centroid position and estimated error in micrometres."""
    image = np.asarray(shot["image"])
    pitch = float(shot["pixel_size_m"]) * 1e6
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
        err.append(float(np.sqrt(p @ ((x - mu) ** 2) / count + 0.12**2 + (0.00035 * mu) ** 2)))
    return {"xy_um": xy, "sigma_um": err, "counts": count}


def acquire(col, compact: bool = False) -> dict:
    """Acquire L1 specimen-out centroid measurements with single-frame exception resilience."""
    state = col.state()
    if state["level"] != "L1":
        raise ValueError("Expected Titan L1")
    sched = design(compact)
    if hasattr(col, "info"):
        info = col.info()
        budget = info.get("budget")
        if budget is not None:
            server_uses_full_acq = "budget_used" in state or "budget_used" in info
            needed = (len(sched) / np.sqrt(2.0)) if server_uses_full_acq else float(len(sched))
            used_now = float(state.get("budget_used", state["acquisitions"])) if server_uses_full_acq else float(state["acquisitions"])
            if used_now + needed > float(budget) + 1e-9:
                raise ValueError("Insufficient remaining acquisitions")
    rows = []
    try:
        for st in sched:
            col.reset()
            col.set_specimen(False)
            for lens, v in zip(LENSES, st["lenses"]):
                col.set_lens(lens, v)
            col.set_deflector(st["coil"], st["drive"], 0.0)
            try:
                shot = col.acquire(exposure_s=0.00015, binning=2)
            except Exception as exc:
                rows.append(st | {"rejected": f"acquire_error: {type(exc).__name__}: {exc}"})
                continue
            try:
                rows.append(st | centroid(shot))
            except ValueError as error:
                rows.append(st | {"rejected": str(error)})
    finally:
        col.reset()
    end_st = col.state()
    rec = {
        "seed": state["seed"],
        "acquisitions": int(end_st["acquisitions"]),
        "images": int(end_st["acquisitions"]),
        "start": int(state["acquisitions"]),
        "rows": rows,
    }
    if "budget_used" in end_st:
        rec["budget_used"] = float(end_st["budget_used"])
        rec["budget_source"] = "server"
    return rec


class Projection:
    """Central-ray nominal model for L1 (public NominalModel only, supports mlm3 & tem_twin3)."""

    def __init__(self):
        NominalModel, CAMERA = oc.import_nominal_model()
        from emtwin.RaySim import Rays

        self.m = NominalModel("L1")
        self.keys = sorted(self.m.base)
        self.base = np.array([self.m.base[k] for k in self.keys], dtype=float)
        self.prior = np.array(
            [oc.prior_sigma(k, self.m.public_nominal[n]) for n, k in self.keys],
            dtype=float,
        )
        self.ray = Rays(
            self.m.scope.source.z,
            np.zeros((1, 4)),
            np.zeros(1),
            np.ones(1),
            np.zeros((1, 2)),
        )
        self.cam = self.m.scope.detector(CAMERA).z

    def predict(self, x: np.ndarray, rows: list[dict]) -> np.ndarray:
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
        return np.array(result, dtype=float)

    def sensitivity(self, x: np.ndarray, rows: list[dict], err: np.ndarray) -> np.ndarray:
        h = 0.001
        J = np.zeros((len(rows), 2, len(x)), dtype=float)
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
                ) / (2.0 * h * err[active])
        return J

    def fit(self, data: list[dict]) -> tuple[dict, dict]:
        rows = [r for r in data if "xy_um" in r]
        if len(rows) < 16 or not set(COILS).issubset(r["coil"] for r in rows):
            raise ValueError("Insufficient valid coil measurements")
        y = np.array([r["xy_um"] for r in rows], dtype=float)
        err = np.array([r["sigma_um"] for r in rows], dtype=float)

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
        std_raw = np.sqrt(np.diag(cov))
        rms = float(np.sqrt(np.mean(opt.fun[: y.size] ** 2)))
        estimates: dict[str, dict[str, list[float]]] = {}
        ids: dict[str, str] = {}
        for (n, k), v, p, s_r in zip(self.keys, self.base + opt.x * self.prior, self.prior, std_raw):
            s_sub = min(1.0, max(1e-6, 1.6 * float(s_r)))
            sig = float(p * s_sub)
            ratio = sig / float(p)
            estimates.setdefault(n, {})[k] = [float(v), sig]
            ids[f"{n}.{k}"] = "well" if ratio < 0.1 else "coarse" if ratio < 0.5 else "not"
        return {
            "estimates": estimates,
            "identifiability": ids,
        }, {
            "nfev": int(opt.nfev + (first.nfev if robust else 0)),
            "converged": bool(opt.success),
            "weighted_rms": rms,
            "xy_rms": rms,
            "robust_refit": robust,
            "uncertainty_factor": 1.6,
            "x_hat": opt.x.tolist(),
            "predicted_um": self.predict(opt.x, rows).tolist(),
        }


def solve(rec: dict, out: Path, team: str = "Solo") -> tuple[dict, dict]:
    """Fit L1 measurements and persist sidecar diagnostics to `out`."""
    out.mkdir(parents=True, exist_ok=True)
    model = Projection()
    rows = rec["rows"]
    sub, diag = model.fit(rows)
    sub.update(
        team=team,
        level="L1",
        seed=rec["seed"],
        acquisitions=rec["acquisitions"],
    )
    diag.update(
        used=sum("xy_um" in r for r in rows),
        rejected=sum("rejected" in r for r in rows),
    )
    for name, obj in [("submission", sub), ("measurements", rec), ("fit", diag)]:
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False))
    return sub, diag
