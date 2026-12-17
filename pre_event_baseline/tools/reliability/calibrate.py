"""Public nominal reference only. No developer or evaluation columns."""

import argparse
from pathlib import Path

import numpy as np
from collect_dev import ROOT, ext, titan_l1

from titan_validation import write

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--other", action="store_true")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/reliability")
    args = parser.parse_args()
    titan_l1.setup()
    m = ext.ColumnModel("L2")
    rows = ext.design("L2", True)
    selected = [i for i, row in enumerate(rows) if ext.C3 in row["settings"]]
    if args.other:
        selected = [i for i in range(len(rows)) if i not in selected]
    dest = args.out / ("nominal_other.json" if args.other else "nominal_c3.json")
    if dest.exists():
        raise FileExistsError("Choose a new --out to preserve the original calibration")
    pred = m.predict(np.zeros(m.size), [rows[i] for i in selected])
    from mlm3.column_oracle.identifiability import NominalModel

    model = NominalModel("L2")
    data = {}
    for i, y in zip(selected, pred):
        shot = ext.observe(model, rows[i], "L2")
        if "xy_um" in shot:
            data[i] = {
                "settings": rows[i],
                "xy_um": shot["xy_um"],
                "offset": (shot["xy_um"] - y).tolist(),
            }
            print(
                i,
                np.round(shot["xy_um"], 2),
                np.round(shot["xy_um"] - y, 3),
                flush=True,
            )
        else:
            data[i] = {"settings": rows[i], "rejected": shot["rejected"]}
        write(dest, data)
