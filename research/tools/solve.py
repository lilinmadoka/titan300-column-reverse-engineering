"""Official organiser CLI entry point for Challenge 2.4 (Titan 300 Column Reverse Engineering).

Matches the exact command line run by the organisers on secret seeds:

    python solve.py --level L3 --seed <secret> --url http://127.0.0.1:8790 --out L3_<secret>.json --team "name"

Supports L1, L2, and L3 against the remote HTTP column-oracle server (--url) as well as
local in-process practice runs (--local, seeds < 1000 only). Never accesses truth() or score().
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import client as cl  # noqa: E402
import physics as ph  # noqa: E402


def open_column(args: argparse.Namespace):
    """Connect to the remote HTTP server (--url) or open a local practice oracle (--local)."""
    if args.local:
        if not (0 <= int(args.seed) < 1000):
            raise ValueError("--local is restricted to practice seeds (< 1000)")
        ph.ensure_setup()
        try:
            from mlm3.column_oracle import ColumnOracle
        except ImportError:
            from tem_twin3.column_oracle import ColumnOracle
        return ColumnOracle(args.level, int(args.seed))
    return cl.connect_column_client(args.url)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--level", required=True, choices=["L1", "L2", "L3"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--url", default="http://127.0.0.1:8790", help="Column-oracle server URL (final runs)")
    ap.add_argument("--local", action="store_true", help="Run the oracle in-process (practice seeds < 1000 only)")
    ap.add_argument("--out", default=None, help="Output submission JSON file (default: <level>_<seed>.json)")
    ap.add_argument("--team", default="Solo", help="Team name written to the submission JSON")
    ap.add_argument("--budget", type=float, default=cl.DEFAULT_BUDGET, help="Acquisition budget in full acquisitions")
    ap.add_argument("--time-limit", type=float, default=cl.DEFAULT_TIME_LIMIT_S, help="Wall-clock limit per seed (s)")
    ap.add_argument("--work-dir", type=Path, default=None, help="Optional directory to keep measurements.json & fit.json")
    ap.add_argument("--no-ml", action="store_true", help="Disable ML warm-start/bias/calibration modules")
    ap.add_argument("--ml-mode", choices=["auto", "full", "bias_cal", "bias_only", "cal_only", "none"], default="auto")
    ap.add_argument("--binning", type=int, default=2)
    args = ap.parse_args(argv)

    out_path = Path(args.out) if args.out else Path(f"{args.level}_{args.seed}.json")
    col = open_column(args)
    sub = cl.solve_blind_column(
        col,
        out_dir=args.work_dir,
        out_file=out_path,
        team=args.team,
        use_ml=not args.no_ml,
        ml_mode=args.ml_mode,
        binning=args.binning,
        budget_limit=args.budget,
        time_limit_s=args.time_limit,
        expected_level=args.level,
        expected_seed=args.seed,
    )
    print(
        f"{out_path}: {sub['images']} images, {sub['acquisitions']:.2f} of {args.budget:.0f} full acquisitions, "
        f"{sub['seconds']:.1f} of {args.time_limit:.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    main()
