"""Solve a fresh public-interface column. This module never requests practice labels."""

import hashlib
import json
import math

import titan_extended as extended
import titan_l1 as l1
from titan_validation import BUDGETS, acquire, order, write

COUNTS = {"L1": 18, "L2": 33, "L3": 52}


def validate(sub, info, schema, count):
    if set(sub) != {
        "team",
        "level",
        "seed",
        "acquisitions",
        "estimates",
        "identifiability",
    }:
        raise ValueError("Unexpected submission fields")
    if not isinstance(sub["team"], str) or not sub["team"].strip():
        raise ValueError("Team required")
    if sub["level"] != info["level"] or sub["seed"] != info["seed"]:
        raise ValueError("Unexpected level or seed")
    if (
        sub["acquisitions"] != count
        or count != info["acquisitions"]
        or (info["budget"] is not None and count > info["budget"])
    ):
        raise ValueError("Acquisition count mismatch")
    expected = {f"{n}.{k}" for n, keys in schema.items() for k in keys}
    if (
        len(expected) != COUNTS[sub["level"]]
        or set(sub["estimates"]) != set(schema)
        or set(sub["identifiability"]) != expected
    ):
        raise ValueError("Mismatched parameter list")
    for n, keys in schema.items():
        if set(sub["estimates"][n]) != set(keys):
            raise ValueError(f"Missing or unexpected parameters for {n}")
        for k in keys:
            pair = sub["estimates"][n][k]
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(
                    type(v) not in (int, float) or not math.isfinite(v) for v in pair
                )
                or pair[1] <= 0
            ):
                raise ValueError(f"Invalid estimate or standard deviation for {n}.{k}")
            if sub["identifiability"][n + "." + k] not in ("well", "coarse", "not"):
                raise ValueError(f"Invalid identifiability for {n}.{k}")


def solve(col, out, level, team, frames=None, isolate=False, compact=False):
    if not team.strip() or level not in COUNTS:
        raise ValueError("Missing level or team")
    if (
        (frames is not None and (frames not in BUDGETS or compact))
        or ((compact or frames) and level != "L1")
        or (isolate and level != "L2")
    ):
        raise ValueError("Wrong measurement plan for level")
    info = col.info()
    if (
        info["level"] != level
        or info["acquisitions"] != 0
        or type(info["seed"]) is not int
    ):
        raise ValueError("Expected a fresh column at the specified level")
    count = (
        (51 if compact else frames or 59)
        if level == "L1"
        else len(extended.design(level, isolate))
    )
    if info["budget"] is not None and count > info["budget"]:
        raise ValueError("Insufficient budget")
    schema = col.hidden_parameters()
    if sum(map(len, schema.values())) != COUNTS[level]:
        raise ValueError("Unexpected instrument schema")
    seed = info["seed"]
    target = out / "ready" / f"{level}_{seed}.json"
    work = out / "diagnostics" / level / str(seed)
    if target.exists() or work.exists():
        raise FileExistsError("Choose a new --out for another run")
    work.mkdir(parents=True)
    write(
        work / "session.json",
        {"info": info, "parameters": schema, "expected_frames": count},
    )
    if level == "L1":
        rec = l1.acquire(col, True) if compact else acquire(col, order()[:count])
        write(work / "measurements.json", rec)
        sub, fit = l1.solve(rec, work, team)
    else:
        rec = extended.collect(col, work, isolate)
        sub = extended.solve(rec, work, team)
        fit = json.loads((work / "fit.json").read_text())
    final = col.info()
    if (
        not fit["converged"]
        or rec["acquisitions"] != count
        or len(rec["rows"]) != count
        or any(final[k] != info[k] for k in ("level", "seed", "budget"))
    ):
        raise ValueError(
            "Instrument changed, count mismatch or solver did not converge"
        )
    validate(sub, final, schema, count)
    write(target, sub)
    write(
        work / "receipt.json",
        {
            "parameters": COUNTS[level],
            "frames": count,
            "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
            "bounds": fit.get("bound_hits", []),
        },
    )
    return target


def rehearse(out, level):
    """Loopback-only official HTTP service with a strict public method allowlist."""
    import threading
    from collections import Counter
    from http.server import ThreadingHTTPServer

    from mlm3.column_oracle.client import ColumnClient
    from mlm3.column_oracle.server import Service, make_handler

    seed, budget = {"L1": (50, 16), "L2": (131, 75), "L3": (3, 96)}[level]
    calls = Counter()

    class PublicOnly(Service):
        def call(self, method, args):
            calls[method] += 1
            if method not in (
                "info",
                "state",
                "hidden_parameters",
                "acquire",
                "set_lens",
                "set_specimen",
                "set_deflector",
                "reset",
            ):
                raise ValueError("Unsupported call during rehearsal")
            return super().call(method, args)

    service = PublicOnly(level, seed, budget=budget)
    with ThreadingHTTPServer(("127.0.0.1", 0), make_handler(service)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = ColumnClient(port=server.server_port)
            path = solve(
                client,
                out,
                level,
                "Solo",
                16 if level == "L1" else None,
                isolate=level == "L2",
            )
        finally:
            server.shutdown()
            thread.join()
    if calls["acquire"] != budget or calls["truth"]:
        raise RuntimeError("Invalid rehearsal call count")
    write(out / "diagnostics" / level / str(seed) / "requests.json", dict(calls))
    print(path, dict(calls))
