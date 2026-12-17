"""Collect public practice observations on the four preassigned development columns."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import titan_extended as ext
import titan_l1

if __name__ == "__main__":
    titan_l1.setup()
    from mlm3.column_oracle import ColumnOracle

    level, seed = sys.argv[1], int(sys.argv[2])
    if seed not in json.loads((ROOT / "outputs/pre_event/protocol.json").read_text())[
        "development"
    ] or level not in ("L2", "L3"):
        raise ValueError("Development cases only")
    out = ROOT / "runs/reliability/dev" / level / str(seed)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "measurements.json").exists():
        raise FileExistsError(out)
    rec = ext.collect(ColumnOracle(level, seed), out, isolate=level == "L2")
    print("DONE", level, seed, len(rec["rows"]), flush=True)
