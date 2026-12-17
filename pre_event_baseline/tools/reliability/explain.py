"""Recreate two development diagnostics using only nominal physics and saved inputs."""

import json

import numpy as np
from collect_dev import ROOT, ext, titan_l1

from titan_validation import write

OUT = ROOT / "outputs/reliability"


def c3_bias():
    model = ext.ColumnModel("L2")
    refs = json.loads((OUT / "nominal_c3.json").read_text())
    samples = [refs[key] for key in sorted(refs, key=int)]
    settings = [r["settings"] for r in samples]
    h = 0.001
    keys = []
    jac = []
    for i, (name, key) in enumerate(model.keys):
        if name != ext.C3:
            continue
        step = np.eye(model.size)[i] * h
        jac.append(
            (
                (model.predict(step, settings) - model.predict(-step, settings))
                / (2 * h)
            ).ravel()
        )
        keys.append(key)
    # Local sensitivity diagnostic with the dominant gun noise term only.
    # This is an approximation and does not claim to reproduce the full fit.
    noise = 0.002 * np.repeat(np.linalg.norm([s["xy_um"] for s in samples], axis=1), 2)
    offset = np.asarray([s["offset"] for s in samples]).ravel() / noise
    design = np.asarray(jac).T / noise[:, None]
    delta = np.linalg.solve(design.T @ design + np.eye(len(keys)), design.T @ offset)
    return dict(zip(keys, delta.tolist(), strict=True))


def current_residuals():
    model = ext.ColumnModel("L3")
    dev = json.loads((ROOT / "outputs/pre_event/protocol.json").read_text())[
        "development"
    ]
    result = {}
    for seed in dev:
        d = ROOT / "runs/reliability/dev/L3" / str(seed)
        rows = json.loads((d / "measurements.json").read_text())["rows"]
        initial = json.loads((d / "baseline/stages.json").read_text())[0]
        upstream = [r for r in rows if r["drive"] == 0]
        reference = next(r["current"] for r in rows if not r["settings"])
        expected = np.log([r["current"] / reference for r in upstream])
        actual = model.log_current(np.array(initial["x"]), upstream)
        result[str(seed)] = float(np.max(np.abs(actual - expected)) / 0.002)
    return result


if __name__ == "__main__":
    titan_l1.setup()
    report = {
        "L2_nominal_linear_bias_prior_units": c3_bias(),
        "L3_baseline_linear_stage_max_current_residual": current_residuals(),
    }
    print(report)
    write(OUT / "diagnosis.json", report)
