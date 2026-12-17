# Titan 300 Column Reverse Engineering (`v4`) — Challenge 2.4

**Machine Learning for Microscopy Hackathon 3 (Dec 15–17, 2026)**  
**Challenge 2.4**: Titan 300 TEM Column Reverse Engineering (`titan_column_L1`, `L2`, `L3`)  
**Physics-Anchored Experimental Design, Iterative Exact-Map Defect Correction, and Zero-Leakage Offline ML Calibration**

[![Demo Video](https://img.shields.io/badge/Demo_Video-1080p_02:16-blue)](demo/TITAN300_DEMO_V4.mp4)
[![Summary](https://img.shields.io/badge/Summary-1--2_Pages-green)](docs/SUMMARY.md)
[![Full Report](https://img.shields.io/badge/Full_Report-Verified-orange)](docs/REPORT.md)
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

### 1. One-Shot 14-Seed Same-Cohort Local Holdout (`v4` vs. Archived `v3`)

Evaluated once on **14 brand-new untouched seeds** strictly disjoint from all 182 prior seen, `dev12`, and consumed `v3`-holdout seeds, with zero post-holdout retuning:

| Level | Cohort (`n`) | Method | Mean Total | SD | Min | Accuracy | Interval | ±2σ Cov | `well` Params | Full Acq (`/3000`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **L2** (33p) | Fresh holdout (`8`) | Archived `v3_sealed` | `0.9601` | `0.0218` | `0.9178` | `0.9661` | `0.9511` | `88.3%` | `28.9 / 33` | `71.42` (`2.38%`) |
| **L2** (33p) | Fresh holdout (`8`) | `v4_pure` (exact maps) | `0.9871` | `0.0018` | `0.9847` | `0.9917` | `0.9801` | `100.0%` | **`33 / 33`** | `169.81` (`5.66%`) |
| **L2** (33p) | Fresh holdout (`8`) | **`v4_ml` (`8/8` wins vs `v3`)** | **`0.9904`** | `0.0036` | `0.9862` | `0.9918` | `0.9884` | `92.8%` | **`33 / 33`** | `169.81` (`5.66%`) |
| **L3** (52p) | Fresh holdout (`6`) | Archived `v3_sealed` | `0.9646` | `0.0066` | `0.9538` | `0.9708` | `0.9554` | `94.6%` | `46.7 / 52` | `120.80` (`4.03%`) |
| **L3** (52p) | Fresh holdout (`6`) | `v4_pure` (exact maps) | `0.9809` | `0.0043` | `0.9736` | `0.9875` | `0.9708` | `99.7%` | **`52 / 52`** | `285.59` (`9.52%`) |
| **L3** (52p) | Fresh holdout (`6`) | **`v4_ml` (`5/6` wins vs `v3`)** | **`0.9842`** | `0.0098` | `0.9649` | `0.9873` | `0.9795` | `90.7%` | **`52 / 52`** | `285.59` (`9.52%`) |

- **100% `well` Identifiability**: Every parameter across all 14 blind holdout columns (`264/264` L2 and `312/312` L3) achieves `σ_cal / σ_prior < 0.10` (`0` coarse, `0` not). On L3 holdout, `49/52` parameters have mean `|err| / σ_prior < 0.05` (`52/52 < 0.10`), and error on the hardest upstream parameter `c1_lens.z_mm` drops **`2.49×`** on the same cohort (`0.1641 -> 0.0659 σ_prior`).

### 2. Clean-Room Zero-`sklearn` Live HTTP Verification (`seed=3`)

Executed from a detached directory in a clean Python environment without `scikit-learn` against live HTTP `column_oracle.server` (L1 cross-checked identically on both `mlm3` and EDMORE-only `tem_twin3`; L2 and L3 verified on EDMORE-only `tem_twin3`):

| Backend Mode | Level | Images | Full Acq (`/3000`) | Budget Used | Wall Time (`/5400 s`) | Total | Accuracy | Interval | ±2σ Cov | `well/coarse/not` | ID Mismatches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `mlm3` | L1 | 59 | 41.719 | `1.39%` | `64.2 s` | **`0.9888`** | 0.9958 | 0.9782 | 100.0% | `18/0/0` | `0` |
| `tem_twin3_only` | L1 | 59 | 41.719 | `1.39%` | `64.3 s` | **`0.9888`** | 0.9958 | 0.9782 | 100.0% | `18/0/0` | `0` |
| `tem_twin3_only` | L2 | 236 | 169.806 | `5.66%` | `390.0 s` | **`0.9950`** | 0.9968 | 0.9923 | 100.0% | `33/0/0` | `0` |
| `tem_twin3_only` | L3 | 445 | 285.594 | `9.52%` | `922.9 s` | **`0.9840`** | 0.9860 | 0.9810 | 98.1% | `52/0/0` | `0` |

---

## Core Physics & Zero-Leakage ML Breakthroughs

1. **Breaking the Axial Translation Null Mode (`11.8×` variance collapse)**: Specimen-out centroid scans suffer a unit-variance rigid-body axial translation null mode (`max z-cov eigval = 1.000`). Inserting the simulated public Au `[001]` calibration crystal (`d_200 = 0.2039 nm`, scattering angle `2θ_B ≈ λ / d_200`) across 27 (L2) / 38 (L3, with 11 `up=True` hysteresis pairs) lens settings with 4-shot burst averaging recovers 4-fold `{200}` Bragg satellites at `SNR > 5,000:1`, pinning `sample.z -> camera.z`.
2. **Condenser Bias Suppression & Blind `DIRECT_8192` Fallback Detection**: Setting `C1 = C2 = 0` with safe gun deflection (`<= 0.70`) eliminates `17–59 µm` `mapA` polynomial truncation bias. Public single-ray peak (`1·w`) and interior Fano factor (`Var/Mean ≈ 1 + w`) statistics blindly catch hidden 8,192-ray Monte Carlo fallback frames and inflate their variance to `N_eff = 8,192`.
3. **Repairing the `_paraxial_map` ODE Bug (`eps_t = 1e-9 -> 1e-6`) + 64-Point Exact-Map Defect Correction**: Stabilizing `emtwin.RaySim._paraxial_map` removes step-size cancellation Jacobian spikes (up to `18,138 µm/σ` on off-axis L3 rays) while blindly accounting for per-row oracle hash jitter. A 2-pass exact `NominalModel._maps()` (`A + B`) 64-point QMC quadrature defect correction plus a global 9-parameter nonlinear upstream current initializer (`70` exact current ratios) lifts `dev12` pure physics to **`0.9874` (L2)** and **`0.9815` (L3)**.
4. **Zero-Leakage Offline `NominalModel` ML (`ML-1 / ML-2 / ML-3`, Pure NumPy)**: Trained strictly offline on public `NominalModel` prior draws (**0 `ColumnOracle` calls**, verified by static AST tests), serialized to `models/ml_L2.json` and `models/ml_L3.json`: amortized RidgeCV warm-starter (`ML-1`), LOCO-CV OOF-gated residual surrogate (`ML-2`, active on only 2 frames per level), and offline LOCO-CV `±2σ` Winkler-optimal uncertainty calibrator (`ML-3`).

---

## Repository Map

| Path | Contents |
|---|---|
| `solve.py`, `client.py`, `physics.py`, `ml_module.py`, `l1_solver.py`, `oracle_compat.py`, `models/` | **Canonical standalone `v4` zero-`sklearn` solver** (byte-for-byte identical to sealed `submission_bundle`; verified in `solver_manifest.sha256.json`) |
| `docs/SUMMARY.md` | **1–2 page Hackathon 3 written summary** (ready for Google Docs submission) |
| `docs/ABSTRACT.md` | Extended technical abstract with full per-parameter & cohort tables |
| `docs/REPORT.md` | Full R&D, paired `dev12` ablation, one-shot `v3` & `v4` holdout, and live HTTP E2E report |
| `docs/VIDEO_SCRIPT.md` | Exact 11-beat `02:16.07` narration timeline synchronized to the demo video |
| `demo/TITAN300_DEMO_V4.mp4` | **1080p 30fps narrated scientific demo video** (`10.19 MB`, `02:16.07`, SHA-256 in `demo/TITAN300_DEMO_V4.sha256`) |
| `research/tools/` | Full `v4` R&D, benchmark, holdout, clean-room HTTP verification, unit/AST test suite (`test_titan_next.py`, 23/23 passing), and video rendering pipeline |
| `research/outputs/` | Complete benchmark/holdout/E2E JSONs, archived `v3_sealed_submission_bundle/`, training models, and SHA-256 manifests |
| `pre_event_baseline/` | Immutable provenance archive of pre-event L1/L2/L3 preparatory baseline (`0.8738` L2 / `0.8067` L3 on `dev12`) |

---

## Provenance & AI-Assisted Engineering Disclosure

- **Pre-Event vs. Hackathon Work**: Pre-event practice built the initial L1 projection solver and specimen-out L2/L3 baseline (`pre_event_baseline/`). All core breakthroughs (Au `{200}` Bragg anchoring, `C1 = C2 = 0` aberration suppression, blind `DIRECT_8192` detection, `_paraxial_map` ODE stabilization, 64-pt exact-map defect correction, global 9-parameter upstream initialization, zero-leakage offline ML, standalone zero-`sklearn` bundle, and 1080p scientific demo video) were created during Hackathon 3.
- **AI Assistance**: AI coding assistance was used to accelerate diagnostic scripting, refactoring, test automation, and documentation under strict human-audited physics, zero-leakage AST checks, and sealed one-shot holdout governance.
