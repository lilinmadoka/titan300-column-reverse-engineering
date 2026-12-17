"""Strict seed-isolation protocol for tools/titan_next.

Never touches the 14 reserved final holdout seeds (8 L2 + 6 L3) or any of the
139 previously observed practice seeds when drawing fresh dev stress-test sets.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "outputs" / "titan_next"
RUN_DIR = ROOT / "runs" / "titan_next"

RESERVED_HOLDOUT_L2 = [428, 10, 195, 990, 841, 98, 579, 995]
RESERVED_HOLDOUT_L3 = [831, 183, 284, 216, 799, 649]
RESERVED_HOLDOUT_ALL = frozenset(RESERVED_HOLDOUT_L2 + RESERVED_HOLDOUT_L3)
LEGACY_DEV = [244, 979, 424, 308]


def _load_previously_seen_seeds() -> dict[str, list[int]]:
    pre = json.loads((ROOT / "outputs" / "pre_event" / "protocol.json").read_text())
    h80 = json.loads((ROOT / "outputs" / "holdout80" / "protocol.json").read_text())
    spot = json.loads((ROOT / "outputs" / "reliability" / "new_plan.json").read_text())
    return {
        "archived_51": list(pre["excluded_archived_ids"]),
        "legacy_dev_4": list(pre["development"]),
        "reserved_holdout_L2_8": list(pre["held_out_L2"]),
        "reserved_holdout_L3_6": list(pre["held_out_L3"]),
        "holdout80_L1_30": list(h80["samples"]["L1"]),
        "holdout80_L2_30": list(h80["samples"]["L2"]),
        "holdout80_L3_20": list(h80["samples"]["L3"]),
        "spot_check_L2_2": list(spot["samples"]["L2"]),
        "spot_check_L3_2": list(spot["samples"]["L3"]),
    }


def forbidden_seed_set() -> set[int]:
    groups = _load_previously_seen_seeds()
    out: set[int] = set()
    for vals in groups.values():
        out.update(int(v) for v in vals)
    out.update(RESERVED_HOLDOUT_ALL)
    return out


def assert_not_reserved_holdout(level: str, seed: int, allow_final_validation: bool = False) -> None:
    if allow_final_validation:
        return
    if int(seed) in RESERVED_HOLDOUT_ALL:
        raise RuntimeError(
            f"BLOCKED: seed {seed} ({level}) is in the 14 reserved final holdout seeds. "
            "Do not touch reserved holdouts until the user approves the single final validation."
        )


def build_protocol(n_l2: int = 12, n_l3: int = 12, tag: str = "titan:next:v2") -> dict:
    groups = _load_previously_seen_seeds()
    # Sanity-check reserved holdout integrity against pre_event/protocol.json
    assert groups["reserved_holdout_L2_8"] == RESERVED_HOLDOUT_L2
    assert groups["reserved_holdout_L3_6"] == RESERVED_HOLDOUT_L3

    forbidden = forbidden_seed_set()
    candidates = [s for s in range(1000) if s not in forbidden]
    ranked = sorted(
        candidates,
        key=lambda s: hashlib.sha256(f"{tag}:{s}".encode("utf-8")).hexdigest(),
    )
    dev_l2 = ranked[:n_l2]
    dev_l3 = ranked[n_l2 : n_l2 + n_l3]

    # Strict disjointness assertions
    s_l2, s_l3 = set(dev_l2), set(dev_l3)
    assert len(s_l2) == n_l2 and len(s_l3) == n_l3
    assert s_l2.isdisjoint(s_l3)
    assert s_l2.isdisjoint(forbidden)
    assert s_l3.isdisjoint(forbidden)
    assert s_l2.isdisjoint(RESERVED_HOLDOUT_ALL)
    assert s_l3.isdisjoint(RESERVED_HOLDOUT_ALL)

    proto = {
        "tag": tag,
        "scope": "Fresh unseen practice dev stress-test sets for tools/titan_next. Zero overlap with 139 previously seen seeds or 14 reserved final holdout seeds.",
        "order": f"ascending sha256('{tag}:{{seed}}') over 0..999 excluding all 153 forbidden seeds",
        "excluded_count": len(forbidden),
        "excluded_groups": {k: len(v) for k, v in groups.items()},
        "reserved_holdout_L2_UNTOUCHED": RESERVED_HOLDOUT_L2,
        "reserved_holdout_L3_UNTOUCHED": RESERVED_HOLDOUT_L3,
        "legacy_dev_regression": LEGACY_DEV,
        "dev_L2": dev_l2,
        "dev_L3": dev_l3,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "protocol.json").write_text(json.dumps(proto, indent=2) + "\n")
    return proto


def load_protocol() -> dict:
    p = OUT_DIR / "protocol.json"
    if not p.exists():
        return build_protocol()
    return json.loads(p.read_text())


if __name__ == "__main__":
    proto = build_protocol()
    print(json.dumps(proto, indent=2))
