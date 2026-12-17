"""Assemble the self-contained, zero-extra-dependency submission bundle under
tools/titan_next/submission_bundle/ with root `solve.py`.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BUNDLE_DIR = HERE / "submission_bundle"
MODELS_SRC = ROOT / "outputs" / "titan_next" / "models"

CORE_FILES = [
    "solve.py",
    "client.py",
    "physics.py",
    "ml_module.py",
    "l1_solver.py",
    "oracle_compat.py",
]
MODEL_FILES = [
    "ml_L2.json",
    "ml_L3.json",
]

BUNDLE_README = """# Titan 300 Column Reverse Engineering (Challenge 2.4) — Standalone Submission Bundle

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
| L1 | 59 | 41.719 | 1.39% | ~64 s |
| L2 | 236 | 169.806 | 5.66% | ~390 s |
| L3 | 445 | 285.594 | 9.52% | ~923 s |

## Bundle Contents

- `solve.py`: Official CLI entry point (`--level`, `--seed`, `--url`, `--out`, `--team`, `--local`, `--budget`, `--time-limit`, `--no-ml`).
- `client.py`: Blind HTTP `ColumnClient` wrapper, atomic nominal+prior fallback writer, official full-acquisition billing, posterior-consistent `identifiability` validator, and soft non-convergence uncertainty guard.
- `physics.py`: `v4` physics-anchored experimental design (27/38 multi-lens Specimen-IN Au `{200}` Bragg anchors with 4-shot burst averaging, objective pre-field tracing, 70 exact `C1/C2` current ratios with global 9-parameter nonlinear upstream warm start, non-caustic `radius_um` + adaptive `binning=1` tight spots, `DIRECT_8192` Fano/single-ray fallback detector), stabilized `_paraxial_map(eps_x=1e-8, eps_t=1e-6)` + blind ODE hash-floor accounting, and 2-pass iterative exact `NominalModel._maps()` (`A` + `B`) 64-point quadrature defect correction (`TitanModelV2`).
- `ml_module.py`: Pure-NumPy inference runtime (`TitanMLRuntime`) for offline prior-only `NominalModel` warm-start, OOF-gated post-exact-map residual discrepancy correction, and offline LOCO-CV Winkler-optimal uncertainty calibration (`sklearn` is never imported during inference).
- `l1_solver.py`: Self-contained L1 projection-column acquisition and solver with single-frame `acquire()` exception resilience.
- `oracle_compat.py`: Public-API import compatibility layer supporting both `mlm3.column_oracle` and EDMORE-only `tem_twin3.column_oracle`.
- `models/ml_L2.json`, `models/ml_L3.json`: Serialized pure-JSON offline prior-only ML bundles (trained strictly on public `NominalModel` prior samples; zero `ColumnOracle` calls).
"""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_bundle() -> dict:
    BUNDLE_DIR.mkdir(parents=True, exist_ok=True)
    models_dst = BUNDLE_DIR / "models"
    models_dst.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, str] = {}
    for fname in CORE_FILES:
        src = HERE / fname
        dst = BUNDLE_DIR / fname
        shutil.copy2(src, dst)
        manifest[fname] = sha256_file(dst)

    for mname in MODEL_FILES:
        src = MODELS_SRC / mname
        dst = models_dst / mname
        shutil.copy2(src, dst)
        manifest[f"models/{mname}"] = sha256_file(dst)

    readme_path = BUNDLE_DIR / "README.md"
    readme_path.write_text(BUNDLE_README)
    manifest["README.md"] = sha256_file(readme_path)

    (BUNDLE_DIR / "bundle_manifest.sha256.json").write_text(
        json.dumps({"files": manifest}, indent=2, sort_keys=True) + "\n"
    )
    return manifest


if __name__ == "__main__":
    m = build_bundle()
    print(json.dumps({"bundle_dir": str(BUNDLE_DIR), "n_files": len(m), "files": sorted(m)}, indent=2))
