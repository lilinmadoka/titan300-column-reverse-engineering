"""Pass a validated in-memory view to the original L2 solver."""

from collect_dev import ext


def for_baseline(rec):
    schedule = ext.design("L2", isolate=True)
    controls = [
        {k: r[k] for k in ("coil", "drive", "settings", "up")} for r in rec["rows"]
    ]
    if (
        rec["level"] != "L2"
        or rec.get("isolate", True) is not True
        or rec["acquisitions"] != len(schedule)
        or controls != schedule
    ):
        raise ValueError("Not an isolated L2 measurement schedule")
    return rec | {"isolate": True}
