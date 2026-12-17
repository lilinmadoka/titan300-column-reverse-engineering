# Titan 300 Column Reverse Engineering (Challenge 2.4) — Standalone Submission Bundle

Self-contained solver for Levels **L1**, **L2**, and **L3**. Requires **only** the official
`MLM3_Challenges/requirements.txt` Python packages (`numpy`, `scipy`, `numba`, `pyyaml`) plus either
`mlm3.column_oracle` or `tem_twin3.column_oracle` (`$EDMORE`). **Zero `scikit-learn` or external repo
dependencies at runtime.**

## Exact Organiser CLI Invocation

```bash
python solve.py --level L1 --seed <secret> --url http://127.0.0.1:8790 --out L1_<secret>.json --team "<team>"
python solve.py --level L2 --seed <secret> --url http://127.0.0.1:8790 --out L2_<secret>.json --team "<team>"
python solve.py --level L3 --seed <secret> --url http://127.0.0.1:8790 --out L3_<secret>.json --team "<team>"
```

Optional local practice run (`seed < 1000`):

```bash
python solve.py --level L3 --seed 3 --local --out L3_3.json --team "<team>"
```

## Resource & Budget Profile (Live HTTP Verification, `--budget 3000`, `5400 s` limit)

| Level | Images | Full Acquisitions (`acquisitions`) | Budget Used | Wall Time |
|---|---:|---:|---:|---:|
| L1 | 59 | 41.719 | 1.39% | ~43 s |
| L2 | 101 | 71.418 | 2.38% | ~108 s |
| L3 | 187 | 120.801 | 4.03% | ~236 s |

## Bundle Contents

- `solve.py`: Official CLI entry point (`--level`, `--seed`, `--url`, `--out`, `--team`, `--local`, `--budget`, `--time-limit`, `--no-ml`).
- `client.py`: Blind HTTP `ColumnClient` wrapper, atomic nominal+prior fallback writer, official full-acquisition billing, posterior-consistent `identifiability` validator, and soft non-convergence uncertainty guard.
- `physics.py`: Specimen-in Au `{200}` Bragg diffraction + 4-pt aperture cubature, `C1=C2=0` aberration-suppressed centroid schedule, non-caustic spot-radius observable, `DIRECT_8192` single-ray/Fano fallback detector, and two-stage robust nonlinear least-squares solver (`TitanModelV2`).
- `ml_module.py`: Pure-NumPy inference runtime (`TitanMLRuntime`) for offline prior-only `NominalModel` warm-start, OOF-gated state-dependent discrepancy correction, and offline OOF-gated uncertainty calibration (`sklearn` is never imported during inference).
- `l1_solver.py`: Self-contained L1 projection-column acquisition and solver with single-frame `acquire()` exception resilience.
- `oracle_compat.py`: Public-API import compatibility layer supporting both `mlm3.column_oracle` and EDMORE-only `tem_twin3.column_oracle`.
- `models/ml_L2.json`, `models/ml_L3.json`: Serialized pure-JSON offline prior-only ML bundles (trained strictly on public `NominalModel` prior samples; zero `ColumnOracle` calls).
