# Physics-Anchored Experimental Design, Exact-Map Defect Correction, and Zero-Leakage ML Calibration for Titan 300 Column Reverse Engineering

**Machine Learning for Microscopy Hackathon 3 (Dec 15–17, 2026) | Challenge 2.4 (`titan_column_L1 / L2 / L3`)**  
**Code Repository**: `https://github.com/lilinmadoka/titan300-column-reverse-engineering` | **Demo Video**: `demo/TITAN300_DEMO_V4.mp4` (`02:16`, 1080p)

---

## 1. Problem & Physical Root Causes

Challenge 2.4 requires inferring **18 (L1), 33 (L2), or 52 (L3)** hidden as-built optical parameters of a Thermo Fisher Titan 300 TEM column (9 lenses, 5 deflectors, C2 aperture height, and magnetic hysteresis), along with calibrated **`1σ` uncertainties** and `well / coarse / not` identifiability labels, strictly from public camera images via `ColumnClient`. Submissions are scored by `Total = 0.6 × Accuracy + 0.4 × Interval` using the Gneiting–Raftery `±2σ` interval score under a 3,000-acquisition and 5,400 s budget.

Fisher Cramér–Rao and residual diagnostics on the public `NominalModel` exposed **four bottlenecks** capping conventional specimen-out centroid fits at `0.81–0.87`:

1. **Rigid-body axial translation null mode**: Specimen-out scans lack an axial anchor at `sample.z`, leaving downstream `.z_mm` positions degenerate (max axial covariance eigenvalue `= 1.000` in L3) with up to 15 parameters `coarse` or `not` identifiable.
2. **Condenser truncation bias & hidden `DIRECT_8192` fallback**: Driving `C1/C2 = 1` with high gun deflection creates `17–59 µm` polynomial truncation bias, while wide beams silently drop from analytic maps (`POLY`) to 8,192 scaled Monte Carlo rays (`DIRECT_8192`), inflating true centroid variance by `~10×`.
3. **Finite-aperture ray-vs-map discrepancy (`2–12 µm`)**: Central-ray and low-order approximations miss finite-cone third-order aberrations on strong lenses.
4. **Paraxial-map ODE bug (`eps_t = 1e-9`)**: Default `eps_t = 1e-9` inside `emtwin.RaySim._paraxial_map` causes step-size cancellation Jacobian spikes up to `18,138 µm/σ` on off-axis L3 rays.

## 2. Method: Physics-First Solver + Zero-Leakage Offline ML (`v4`)

We address all four strictly via public APIs in a standalone pure-NumPy/SciPy CLI (`solve.py`, **zero `scikit-learn` runtime dependency**, compatible with both `mlm3` and EDMORE-only `tem_twin3`):

- **Au `{200}` Bragg anchoring + spot radii + upstream initialization**: Inserting the simulated public Au `[001]` crystal (`d_200 = 0.2039 nm`, scattering angle `2θ_B ≈ λ / d_200`) across 27 (L2) / 38 (L3, including 11 `up=True` hysteresis pairs) lens settings with 4-shot burst averaging measures 4-fold Bragg satellites at `SNR > 5,000:1`. Paired with `C1 = C2 = 0` downstream scans, 70 exact upstream current ratios with a global 9-parameter nonlinear initializer, and non-caustic spot radii (`radius_um`) + `binning=1` probes, max axial Fisher variance collapses `11.8×` (`1.000 -> 0.084`).
- **Blind `DIRECT_8192` detection & 64-pt exact-map defect correction**: Public single-ray peak fraction (`1·w`) and interior Fano factor (`Var/Mean ≈ 1 + w`) blindly flag `DIRECT_8192` frames (`N_eff = 8,192`). Stabilizing `_paraxial_map` to `eps_x = 1e-8, eps_t = 1e-6` restores smooth Jacobians while folding blind per-row oracle hash jitter into Stage-2 noise floors. Stage 2 executes a **2-pass iterative defect correction** using exact public `NominalModel._maps()` (`A + B`) integrated over 64-point QMC aperture quadrature with IRLS `soft_l1` covariance.
- **Zero-leakage offline `NominalModel` ML**: Three pure-NumPy JSON models (`models/ml_L2.json`, `models/ml_L3.json`) are trained strictly offline on `NominalModel` prior draws (**0 `ColumnOracle` calls**, verified by AST tests): **ML-1** warm-starter (`240` synthetic columns, accepted only when lowering Stage-1 physics loss), **ML-2** OOF-gated residual surrogate (`14` full-camera prior columns, active on only `2` frames per level where LOCO-CV cuts MSE `>= 25%`), and **ML-3** LOCO-CV `±2σ` Winkler-optimal uncertainty calibrator tightening conservative `100%`-coverage physics intervals.

## 3. Quantitative Results (Local Simulator Evaluations · Official Metric)

*All scores below are local simulator evaluations under the official metric; organisers evaluate separately on secret seeds.* After archiving `v3` on the original 14-seed holdout (`L2: 0.9604`, `L3: 0.9660`), we developed `v4` strictly on 24 unseen `dev12` seeds and `NominalModel`, then ran a single **head-to-head holdout** on **14 brand-new untouched seeds** (disjoint from all 182 prior seeds) with zero post-holdout retuning:

| Cohort (Official Metric) | Level | Method | Mean Total | Acc | Interval | ±2σ Cov | `well` | Full Acq (`/3000`) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `dev12` (12 seeds) | L2 | Pre-event baseline → **`v4_ml` (12/12W)** | `0.8738` → **`0.9924`** | `0.9934` | `0.9908` | `95.0%` | **`33/33`** | `169.81` (`5.66%`) |
| `dev12` (12 seeds) | L3 | Pre-event baseline → **`v4_ml` (12/12W)** | `0.8067` → **`0.9884`** | `0.9899` | `0.9861` | `97.3%` | **`52/52`** | `285.59` (`9.52%`) |
| **Fresh `v4` Holdout (8)** | **L2** | Archived `v3_sealed` | `0.9601` | `0.9661` | `0.9511` | `88.3%` | `28.9/33` | `71.42` (`2.38%`) |
| **Fresh `v4` Holdout (8)** | **L2** | `v4_pure` → **`v4_ml` (8/8W vs `v3`)** | `0.9871` → **`0.9904`** | `0.9918` | `0.9884` | `92.8%` | **`33/33`** | `169.81` (`5.66%`) |
| **Fresh `v4` Holdout (6)** | **L3** | Archived `v3_sealed` | `0.9646` | `0.9708` | `0.9554` | `94.6%` | `46.7/52` | `120.80` (`4.03%`) |
| **Fresh `v4` Holdout (6)** | **L3** | `v4_pure` → **`v4_ml` (5/6W vs `v3`)** | `0.9809` → **`0.9842`** | `0.9873` | `0.9795` | `90.7%` | **`52/52`** | `285.59` (`9.52%`) |

- **Precision & Identifiability**: On the 6 untouched L3 holdout seeds, **52/52** parameters are `well`-identified (`σ_cal / σ_prior < 0.10`), **49/52** have mean `|err| / σ_prior < 0.05` (all 52 `< 0.10`), and hardest `c1_lens.z_mm` error drops **`2.49×`** on the same cohort (`0.1641 -> 0.0659 σ_prior`). All 33/33 L2 parameters stay `< 0.03 σ_prior`.
- **Clean-Room Zero-`sklearn` Live HTTP E2E (`seed=3`)**: **L1** cross-checked identically on both `mlm3` and `tem_twin3` (**`0.9888`**, `41.72` acq, `64 s`, `18/18 well`); **L2** (**`0.9950`**, `169.81` acq, `390 s`, `100%` cov, `33/33 well`) and **L3** (**`0.9840`**, `285.59` acq = `9.52% < 10%` budget, `923 s / 5400 s`, `98.1%` cov, `52/52 well`) verified on EDMORE-only `tem_twin3` with `0` identifiability mismatches.

## 4. Provenance, Reproducibility & AI Disclosure

Pre-event practice produced the frozen L1 solver and specimen-out L2/L3 baseline (`0.8738` L2 / `0.8067` L3 on `dev12`), archived under `pre_event_baseline/`. All physics breakthroughs, exact-map defect correction, zero-leakage offline ML, and the standalone zero-`sklearn` CLI bundle were built during the hackathon, verified by `23/23` unit/AST governance tests and SHA-256 manifests. AI coding assistance accelerated diagnostics, testing, and documentation under human-audited physics and one-shot holdout governance.
