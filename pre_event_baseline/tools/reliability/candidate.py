import json
import sys
import time

from collect_dev import ROOT, titan_l1

import titan_reliable as rel


def candidate(level, seed, weighted=False):
    arm = "weighted" if weighted else "candidate"
    if level not in ("L2", "L3") or (weighted and level != "L2"):
        raise ValueError("Unexpected arm")
    if (
        seed
        not in json.loads((ROOT / "outputs/pre_event/protocol.json").read_text())[
            "development"
        ]
    ):
        raise ValueError("Development only")
    d = ROOT / "runs/reliability/dev" / level / str(seed)
    path = d
    deadline = time.monotonic() + 1800
    while time.monotonic() < deadline:
        try:
            rec = json.loads((path / "measurements.json").read_text())
            if rec["acquisitions"] == len(rel.plan(level)):
                break
        except (FileNotFoundError, json.JSONDecodeError):
            pass
        time.sleep(3)
    else:
        raise TimeoutError("No completed record")
    if (rec["level"], rec["seed"]) != (level, seed):
        raise ValueError("Mismatched record")
    schema = rel.Model(level).m.hidden_parameters()
    try:
        ref = (
            json.loads((ROOT / "outputs/reliability/nominal_c3.json").read_text())
            if level == "L2"
            else None
        )
        noise = (
            json.loads((ROOT / "outputs/reliability/nominal_other.json").read_text())
            if weighted
            else None
        )
        rel.solve(rec, d / arm, schema, reference=ref, discrepancy=noise)
    except RuntimeError as exc:
        print(level, seed, exc, flush=True)
        if not (d / arm / "fit.json").is_file():
            raise
    print(
        level,
        seed,
        json.loads((d / arm / "fit.json").read_text())["stages"],
        flush=True,
    )


if __name__ == "__main__":
    titan_l1.setup()
    weighted = "--weighted" in sys.argv
    for seed in map(int, [arg for arg in sys.argv[2:] if arg != "--weighted"]):
        candidate(sys.argv[1], seed, weighted)
