# Titan 300 Column Reverse Engineering (`v4`) — Challenge 2.4

> **Post-submission erratum · 19 December 2026**
>
> [Read the corrections](ERRATA.md) before using the archived reports or demo. The L3 physics-only count is 47.5/52. We withdraw the video’s signal-to-noise claim. [Original submission](https://github.com/lilinmadoka/titan300-column-reverse-engineering/tree/ca91fc066528b55a2cad1e3bf7270dde7833d004) · Solver and weights unchanged.

**Machine Learning for Microscopy Hackathon 3 (Dec 15–17, 2026)**  
**Challenge 2.4**: Titan 300 TEM Column Reverse Engineering (`titan_column_L1`, `L2`, `L3`)  
**Physics-Anchored Experimental Design, Iterative Exact-Map Defect Correction, and Offline ML Calibration**

[![Demo Video](https://img.shields.io/badge/Demo_Video-1080p_02:16-blue)](demo/TITAN300_DEMO_V4.mp4)
[![Summary](https://img.shields.io/badge/Summary-1--2_Pages-green)](docs/SUMMARY.md)
[![Full Report](https://img.shields.io/badge/Full_Report-Archived-orange)](docs/REPORT.md)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Quick Start (Exact Organiser CLI — Zero `scikit-learn` Required)

This repository places the standalone **`v4`** solver directly at the root. Runtime requires **only** the official `MLM3_Challenges/requirements.txt` packages (`numpy`, `scipy`, `numba`, `pyyaml`) plus either `mlm3.column_oracle` or EDMORE-only `tem_twin3.column_oracle` (`$EDMORE`).

```bash
git clone https://github.com/lilinmadoka/titan300-column-reverse-engineering.git
cd titan300-column-reverse-engineering

# Official evaluation server invocation (L1 / L2 / L3)
python solve.py --level L1 --seed <secret> --url http://127.0.0.1:8790 --out L1_<secret>.json --team "<team>"
python solve.py --level L2 --seed <secret> --url http://127.0.0.1:8790 --out L2_<secret>.json --team "<team>"
python solve.py --level L3 --seed <secret> --url http://127.0.0.1:8790 --out L3_<secret>.json --team "<team>"

# Optional local practice run (seed < 1000)
python solve.py --level L3 --seed 3 --local --out L3_3.json --team "<team>"
```

---

## Headline Results (Local Simulator Evaluations · Official Metric)

*All scores below are local simulator evaluations using the official scoring function (`Total = 0.6 × Accuracy + 0.4 × Interval`, Gneiting–Raftery `±2σ` interval score on submitted `[value, 1σ]` estimates). Organisers evaluate separately on secret seeds.*

### 1. Local holdout on the same 14 practice columns (`v4` vs. Archived `v3`)

The [protocol](research/outputs/protocol_v4.json) lists the practice seeds. The table retains the original score rounding. See the [erratum](ERRATA.md) for verification limits.

| Level | Cohort (`n`) | Method | Mean Total | SD | Min | Accuracy | Interval | ±2σ Cov | Mean self-reported `well` | Full Acq (`/3000`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **L2** (33p) | Local holdout (`8`) | Archived `v3_sealed` | `0.9601` | `0.0218` | `0.9178` | `0.9661` | `0.9511` | `88.3%` | `28.9 / 33` | `71.42` (`2.38%`) |
| **L2** (33p) | Local holdout (`8`) | `v4_pure` (exact maps) | `0.9871` | `0.0018` | `0.9847` | `0.9917` | `0.9801` | `100.0%` | **`33 / 33`** | `169.81` (`5.66%`) |
| **L2** (33p) | Local holdout (`8`) | **`v4_ml` (`8/8` wins vs `v3`)** | **`0.9904`** | `0.0036` | `0.9862` | `0.9918` | `0.9884` | `92.8%` | **`33 / 33`** | `169.81` (`5.66%`) |
| **L3** (52p) | Local holdout (`6`) | Archived `v3_sealed` | `0.9646` | `0.0066` | `0.9538` | `0.9708` | `0.9554` | `94.6%` | `46.7 / 52` | `120.80` (`4.03%`) |
| **L3** (52p) | Local holdout (`6`) | `v4_pure` (exact maps) | `0.9809` | `0.0043` | `0.9736` | `0.9875` | `0.9708` | `99.7%` | **`47.5 / 52`** | `285.59` (`9.52%`) |
| **L3** (52p) | Local holdout (`6`) | **`v4_ml` (`5/6` wins vs `v3`)** | **`0.9842`** | `0.0098` | `0.9649` | `0.9873` | `0.9795` | `90.7%` | **`52 / 52`** | `285.59` (`9.52%`) |

The final solver labeled every parameter `well` based on its reported uncertainty. The jury evaluates identifiability separately. On L3, learning raised the interval score, while mean point accuracy fell slightly and coverage dropped from 311/312 to 283/312. For C1 lens position, mean absolute error in prior standard deviations fell from 0.1641 in v3 to 0.0659 in the final model.

### 2. Clean-Room Zero-`sklearn` Live HTTP Verification (`seed=3`)

Executed from a detached directory in a clean Python environment without `scikit-learn` against live HTTP `column_oracle.server` (L1 cross-checked identically on both `mlm3` and EDMORE-only `tem_twin3`; L2 and L3 verified on EDMORE-only `tem_twin3`):

| Backend Mode | Level | Images | Full Acq (`/3000`) | Budget Used | Wall Time (`/5400 s`) | Total | Accuracy | Interval | ±1.96σ Cov | `well/coarse/not` | Internal label mismatches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `mlm3` | L1 | 59 | 41.719 | `1.39%` | `64.2 s` | **`0.9888`** | 0.9958 | 0.9782 | 100.0% | `18/0/0` | `0` |
| `tem_twin3_only` | L1 | 59 | 41.719 | `1.39%` | `64.3 s` | **`0.9888`** | 0.9958 | 0.9782 | 100.0% | `18/0/0` | `0` |
| `tem_twin3_only` | L2 | 236 | 169.806 | `5.66%` | `390.0 s` | **`0.9950`** | 0.9968 | 0.9923 | 100.0% | `33/0/0` | `0` |
| `tem_twin3_only` | L3 | 445 | 285.594 | `9.52%` | `922.9 s` | **`0.9840`** | 0.9860 | 0.9810 | 98.1% | `52/0/0` | `0` |

---

## Physics and offline learning

1. The L3 design combines centroid measurements, gold diffraction, spot radii and 70 public beam-current readings. The largest axial covariance eigenvalue at the nominal model fell from 1.000 to 0.084 across the two designs. See [interpretation and limitations](ERRATA.md).
2. Image statistics flag potential 8,192-ray fallback frames. The solver adjusts estimated noise for these frames.
3. The solver changes the numerical differentiation step and applies two passes of 64-point quadrature correction to the nominal optical maps.
4. Offline training on nominal-model simulations supplies a warm start, a gated residual correction and uncertainty calibration. The runtime loads weights from `models/ml_L2.json` and `models/ml_L3.json`.

---

## Repository Map

The reports, demo and research scripts below are archived as submitted. [Dated corrections](ERRATA.md) apply to these materials.

| Path | Contents |
|---|---|
| `solve.py`, `client.py`, `physics.py`, `ml_module.py`, `l1_solver.py`, `oracle_compat.py`, `models/` | **Canonical standalone `v4` zero-`sklearn` solver** (byte-for-byte identical to sealed `submission_bundle`; verified in `solver_manifest.sha256.json`) |
| `docs/SUMMARY.md` | Archived written summary |
| `docs/ABSTRACT.md` | Extended technical abstract with full per-parameter & cohort tables |
| `docs/REPORT.md` | Full R&D, paired `dev12` ablation, `v3` & `v4` holdout, and live HTTP E2E report |
| `docs/VIDEO_SCRIPT.md` | Exact 11-beat `02:16.07` narration timeline synchronized to the demo video |
| `demo/TITAN300_DEMO_V4.mp4` | **1080p 30fps narrated scientific demo video** (`10.19 MB`, `02:16.07`, SHA-256 in `demo/TITAN300_DEMO_V4.sha256`) |
| `research/tools/` | Full `v4` R&D, benchmark, holdout, clean-room HTTP verification, unit/AST test suite (`test_titan_next.py`, 23/23 in the development layout, see [reproduction notes](ERRATA.md)), and video rendering pipeline |
| `research/outputs/` | Archived benchmark/holdout/E2E JSONs, archived `v3_sealed_submission_bundle/`, training models, and SHA-256 manifests |
| `pre_event_baseline/` | Immutable provenance archive of pre-event L1/L2/L3 preparatory baseline (`0.8738` L2 / `0.8067` L3 on `dev12`) |

---

## Provenance & AI-Assisted Engineering Disclosure

The initial L1 solver and specimen-out L2/L3 baseline predate the hackathon. The competition work added the gold reference, numerical corrections, upstream initialization, offline learning, solver packaging and demo. AI tools assisted with coding, diagnostics, testing, analysis, documentation and presentation.
