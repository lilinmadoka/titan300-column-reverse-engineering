"""Trace the two original solver calls on isolated public development runs."""

import json
import sys
import time
from unittest.mock import patch

from collect_dev import ROOT, ext, titan_l1
from legacy import for_baseline


def trace(level, seed):
    if seed not in json.loads((ROOT / "outputs/pre_event/protocol.json").read_text())[
        "development"
    ] or level not in ("L2", "L3"):
        raise ValueError("Development cases only")
    directory = ROOT / "runs/reliability/dev" / level / str(seed)
    count = len(ext.design(level, level == "L2"))
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        try:
            rec = json.loads((directory / "measurements.json").read_text())
            if len(rec["rows"]) == count:
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(2)
    else:
        raise TimeoutError("No completed development record")
    if (rec["seed"], rec["level"]) != (seed, level):
        raise ValueError("Mismatched record")
    out = directory / "baseline"
    out.mkdir()
    stages = []
    solver = ext.least_squares

    def traced(fun, x0, **options):
        start = time.monotonic()
        r = solver(fun, x0, **options)
        stages.append(
            {
                "loss": options.get("loss", "linear"),
                "status": r.status,
                "nfev": r.nfev,
                "cost": float(r.cost),
                "optimality": float(r.optimality),
                "seconds": time.monotonic() - start,
                "x": r.x.tolist(),
            }
        )
        (out / "stages.json").write_text(json.dumps(stages, indent=2, allow_nan=False))
        print(level, seed, r.status, r.nfev, r.cost, r.optimality, flush=True)
        return r

    with patch.object(ext, "least_squares", traced):
        ext.solve(for_baseline(rec) if level == "L2" else rec, out)


if __name__ == "__main__":
    titan_l1.setup()
    for level in ["L3", "L2"]:
        for seed in sys.argv[1:]:
            trace(level, int(seed))
