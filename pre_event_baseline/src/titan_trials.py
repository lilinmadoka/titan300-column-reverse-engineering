"""Reproduce the offline report in a fresh directory, using one simulator at a time."""

from titan_results import CHECK, ONLINE, PAIRED, render


def run(source, out, team):
    from mlm3.column_oracle import ColumnOracle

    import titan_extended as extended
    import titan_l1
    import titan_policy as policy

    policy.run(source / "titan", out / "L1", team=team)
    for cohort, seeds, arms in [
        ("paired", PAIRED, ("pilot", "random16")),
        ("online", ONLINE, ("pilot", "fixed", "adaptive")),
    ]:
        for seed in seeds:
            for name in arms:
                path = out / cohort / str(seed) / name
                policy.online(
                    ColumnOracle("L1", seed),
                    path,
                    team,
                    adaptive=name == "adaptive",
                    budget=16 if name in ("pilot", "random16") else 28,
                    randomized=name == "random16",
                )
                print(path, titan_l1.evaluate(path), flush=True)
    for variant in ("L2", "L3", "isolated"):
        isolate = variant == "isolated"
        level = "L2" if isolate else variant
        for seed in (3, *CHECK):
            path = out / variant / str(seed)
            record = extended.collect(ColumnOracle(level, seed), path, isolate)
            extended.solve(record, path, team)
            if seed == 3 and not isolate:
                extended.audit(record, path)
            print(path, extended.evaluate(path), flush=True)
    render(out, out)
