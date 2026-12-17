# Physics-Anchored Experimental Design, Exact-Map Defect Correction, and Zero-Leakage ML Calibration for Titan 300 Column Reverse Engineering (Challenge 2.4)

**Competition**: Machine Learning for Microscopy Hackathon 3 (Dec 15–17, 2026)  
**Challenge**: 2.4 — Titan 300 TEM Column Reverse Engineering (Levels L1, L2, L3)  
**Deliverables**: Self-contained CLI solver (`solve.py`, zero extra dependencies beyond official `requirements.txt`, compatible with both `mlm3` and EDMORE-only `tem_twin3`), 1–2 page competition summary (`SUMMARY.md`), full verification report (`REPORT.md`), and 1080p narrated demo video (`TITAN300_DEMO_V4.mp4`, `02:16`).

---

## 1. Executive Summary

Reverse-engineering all 52 hidden as-built optical parameters of a Titan 300 TEM column (`L3`: 9 lenses, 5 deflectors, C2 aperture, and magnetic hysteresis) from noisy camera images faces four compounding physical bottlenecks: **(1) a rigid-body axial translation null mode** in specimen-out centroid scans, **(2) hidden Monte Carlo ray-budget collapse (`DIRECT_8192`)** and condenser polynomial truncation bias (`17–59 µm`), **(3) finite-aperture ray-vs-map discrepancy (`2–12 µm`)**, and **(4) an ODE step-size cancellation bug (`eps_t = 1e-9`) inside `emtwin.RaySim._paraxial_map`** that produced Jacobian spikes up to `18,138 µm/σ` on off-axis L3 `gun_deflector + C1/C2` rays.

We resolve all four strictly through the public `ColumnClient` / `NominalModel` API without ever touching hidden truth or `ColumnOracle` seeds during ML training (`v4`, promoted after beating our archived `v3` bundle head-to-head on a brand-new untouched 14-seed blind holdout):

- **L1 (18 params, live HTTP `seed=3`, `mlm3` & `tem_twin3_only`)**: **`0.9888`** total (`0.9958` acc, `0.9782` interval, `100%` coverage, `18/18` `well`) in **59 images / `41.72` full acq** (`1.39%` of budget, `64 s`).
- **Live Clean-Room Zero-`sklearn` EDMORE-Only (`tem_twin3`) HTTP E2E (`seed=3`)**: L2 **`0.9950`** (`100%` cov, `33/33` `well`, `169.81` full acq, `390 s`); L3 **`0.9840`** (`98.1%` cov, `52/52` `well`, `285.59` full acq, `923 s` — `17.1%` of `5400 s` limit, `0` identifiability mismatches).
- **L2 (33 params, fresh 8-seed local simulator holdout, official metric)**: **`0.9904 ± 0.0036`** mean total (`min 0.9862`, `max 0.9949`, `0.9918` acc, `0.9884` interval, `92.8%` ±2σ coverage, **`33/33` `well` on every seed**, `33/33` mean $|\text{err}|/\sigma_{\text{prior}} < 0.05$; same-cohort progression `v3 0.9601 -> v4_pure 0.9871 -> v4_ml 0.9904`, **`+0.0304`** over archived `v3`, **8/8 wins**) in **236 images / `169.81` full acq** (`5.66%` of budget).
- **L3 (52 params, fresh 6-seed local simulator holdout, official metric)**: **`0.9842 ± 0.0098`** mean total (`min 0.9649`, `max 0.9908`, `0.9873` acc, `0.9795` interval, `90.7%` ±2σ coverage, **`52/52` `well` on every seed**, `49/52` mean $|\text{err}|/\sigma_{\text{prior}} < 0.05$, `52/52 < 0.10`; same-cohort progression `v3 0.9646 -> v4_pure 0.9809 -> v4_ml 0.9842`, **`+0.0196`** over archived `v3`, **5/6 wins**; separately on `dev12`, **`+0.1817`** over pre-event baseline `0.8067`) in **445 images / `285.59` full acq** (`9.52% < 10%` of budget). *(All holdout and HTTP scores below are local simulator evaluations using the official scoring function; organisers score separately on secret seeds.)*

---

## 2. Physics-First Experimental Design & Exact-Map Inverse Solver (`physics.py`)

Root-cause Fisher CRB and residual diagnosis on the public `NominalModel` drove eight physical breakthroughs:

1. **Breaking the Global Axial-Shift Null Mode with Multi-Lens Specimen-IN Au `{200}` Bragg Anchoring**: In specimen-out schedules, downstream `.z_mm` parameters share a near-singular rigid-body translation eigenvector (`var = 0.974` L2, `1.000` L3). Inserting the simulated public Au `[001]` calibration crystal (`d_{200} = 0.2039 nm`, scattering angle $2\theta_B \approx \lambda / d_{200}$) across `27` (L2) / `38` (L3, including `11` `up=True` hysteresis pairs) multi-lens settings with 4-shot burst averaging recovers 4-fold symmetric `{200}` Bragg satellites at $\text{SNR} > 5{,}000:1$, pinning the exact `sample.z -> camera.z` transfer matrix.
2. **Eliminating Condenser Aberration Bias (`C1 = C2 = 0`, `gun_deflector <= 0.70`)**: Switching `C1 = C2 = 0` on downstream centroid probes and capping gun drive at `0.70` suppresses `mapA` polynomial truncation error from `17–59 µm` to `< 0.2 µm`.
3. **Public-Image `DIRECT_8192` Fallback Detection**: `detect_direct_fallback()` identifies hidden 8,192-ray Monte Carlo fallback frames purely from public pixel statistics (single-ray peak fraction and interior adjacent-pixel Fano factor $\text{Var}/\text{Mean} \approx 1 + w$) and inflates centroid variance to $N_{\text{eff}} = 8192$.
4. **Non-Caustic Spot-Radius (`radius_um`) + Adaptive `binning=1` High-Precision Probes**: Measuring `34` (L2) / `79` (L3) non-caustic beam radii plus `10` `binning=1` tight spots sharply resolves lens half-widths, axial positions, and objective pre-field coupling.
5. **Iterative Exact `NominalModel._maps()` (`A` + `B`) 64-Point QMC Defect Correction (`v4`)**: Rather than stopping at central-ray or 4-point approximations, Stage 2 executes a 2-pass defect correction using the exact public `NominalModel._maps()` (`A` + `B`) polynomial maps integrated over a 64-point QMC aperture quadrature with IRLS `soft_l1` covariance. This eliminates virtually all `2–12 µm` finite-aperture ray-vs-map bias, lifting pure physics on `dev12` from `0.9553 -> 0.9874` (L2) and `0.9172 -> 0.9815` (L3) with `100%` coverage.
6. **Stabilized `_paraxial_map(eps_x=1e-8, eps_t=1e-6)` + Blind ODE Hash-Floor Accounting (`v4`)**: We discovered that `emtwin.RaySim._paraxial_map`'s default `eps_t=1e-9` triggers ODE step-size cancellation spikes (up to `18,138 µm/σ`) on off-axis L3 rays. Stabilizing `_paraxial_map` to `eps_x=1e-8, eps_t=1e-6` yields $C^\infty$-smooth Jacobians, while `predict_exact_maps()` blindly estimates the oracle's own per-row `eps_t=1e-9` hash jitter (`hash_sig_xy`, `hash_rad_bad`) and adds it directly into Stage-2 noise floors.
7. **Global 9-Parameter Nonlinear Upstream Current Initializer (`v4`)**: Solving `C1/C2/c2_aperture` globally on `70` exact current ratios (including a zero-field `i0` reference and `10` `up=True` hysteresis pairs) before Stage 1 with `x_scale="jac"` and preserved `x0[up_idx]` during ML-1 warm-start merging eliminates wrong-branch focal crossover traps entirely.
8. **Two-Stage Robust Optimization with Soft Degradation**: Stage 1 fits centroids + regularized log-currents; Stage 2 runs exact-map defect correction over centroids, Stage-1-matched Au `{200}` Bragg vectors, non-caustic radii, and exact current ratios. If an extreme column hits the iteration limit with finite, low residual (`xy_rms < 10`), `client.py` conservatively inflates uncertainty by `1.5×` (capped at `prior_sigma`).

---

## 3. Zero-Leakage Physics-Informed ML & 100% `well` Identifiability (`ml_module.py`)

Every ML component is trained **strictly offline** on synthetic columns drawn from the public prior on `NominalModel(level)` (**zero `ColumnOracle(seed)` calls**; verified by static AST audit), serialized to JSON (`models/ml_L2.json`, `models/ml_L3.json`), and executed in **100% pure NumPy** at inference time (no `scikit-learn` runtime dependency):

1. **ML-1 — Amortized Warm-Starter**: RidgeCV trained on `240` prior-sampled ray columns predicts `x_init` from normalized observables ($R^2 = 0.8121$ L2, $0.6391$ L3; val RMSE `0.4167` / `0.5433` $\sigma_{\text{prior}}$), accepted only when it strictly lowers the exact physics Stage-1 objective while preserving the nonlinear upstream current start `x0[up_idx]`.
2. **ML-2 — OOF-Gated Post-Exact-Map Discrepancy Surrogate**: Trained on `14` full-camera prior columns (`NominalModel`), per-frame RidgeCV models only residual bias left after exact-map defect correction and activates **only** where LOCO-CV reduces MSE by $\ge 25\%$ (`2` frames in L2, `2` in L3 — confirming the physics exact-map model already removed ~98% of the `v3` bias).
3. **ML-3 — Offline LOCO-CV Winkler-Optimal Uncertainty Calibrator**: Learns group-wise uncertainty multipliers (`[0.30, 2.50]` bounds centered at `1.0`) directly maximizing the exact Winkler interval score $S_{\text{itv}}$ on offline LOCO-CV residuals. Because `v4` pure physics eliminates systematic bias (`100%` coverage at uniform `1.6×`), **both L2 and L3 pass the offline OOF gate** (`{'pre_bias': True, 'post_bias': True}`): offline LOCO-CV interval score rises from `0.97888 -> 0.98986` on L2 (`cov 1.000 -> 0.963`) and `0.97109 -> 0.98441` on L3 (`cov 1.000 -> 0.952`). On `dev12`, `v4_ml_full` wins **12/12 on L2** (`0.9874 -> 0.9924`) and **12/12 on L3** (`0.9815 -> 0.9884`).

### L3 52-Parameter Identifiability & Hardest Upstream Parameters (`v4` Holdout)

Submitted `identifiability` verdicts are computed strictly from calibrated posterior uncertainty $\sigma_{\text{cal}} / \sigma_{\text{prior}}$ (`< 0.10` well, `0.10–0.50` coarse, `>= 0.50` not; `0` mismatches across all live HTTP runs). Across all 14 brand-new `v4` blind holdout seeds, **33/33 L2 parameters (`264/264`) and 52/52 L3 parameters (`312/312`) achieve `well` identifiability (zero `coarse`, zero `not`)**. Every single L2 parameter has mean $|\text{err}|/\sigma_{\text{prior}} < 0.03$ (worst: `projector_lens_2.z_mm` at `0.0280`), and 49/52 L3 parameters have mean $|\text{err}|/\sigma_{\text{prior}} < 0.05$ (52/52 `< 0.10`):

| Hardest L3 Parameters (Same 6 Fresh `v4` Holdout Seeds) | `v3_sealed` Mean $\|\text{err}\|/\sigma_{\text{prior}}$ | `v4_ml` Mean $\|\text{err}\|/\sigma_{\text{prior}}$ | Error Reduction | `v4` Mean $\sigma_{\text{cal}}/\sigma_{\text{prior}}$ | `v4` Accuracy | `v4` ±2σ Coverage |
|---|---:|---:|---:|---:|---:|---:|
| `c1_lens.z_mm` | `0.1641` | **`0.0659`** | `2.49×` | `0.0510` | `0.9341` | `83.3%` |
| `c2_lens.z_mm` | `0.1252` | **`0.0601`** | `2.08×` | `0.0416` | `0.9399` | `83.3%` |
| `c2_aperture.z_mm` | `0.1148` | **`0.0589`** | `1.95×` | `0.0395` | `0.9411` | `83.3%` |
| `c3_lens.z_mm` | `0.0879` | **`0.0492`** | `1.79×` | `0.0323` | `0.9508` | `66.7%` |
| `c3_lens.hysteresis` | `0.1174` | **`0.0392`** | `2.99×` | `0.0554` | `0.9608` | `83.3%` |
| `gun_deflector.z_mm` | `0.0812` | **`0.0336`** | `2.42×` | `0.0219` | `0.9664` | `66.7%` |

---

## 4. Quantitative Validation Summary

| Evaluation Cohort | Level | Method | Conv | Mean Total | SD | Min | Accuracy | Interval | Coverage | Full Acq (/3000) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `dev12` (12 fresh seeds) | L2 | Pre-event `rel_weighted` | 12/12 | `0.8738` | `0.0244` | `0.8315` | `0.8887` | `0.8514` | `98.2%` | `53.03` |
| `dev12` (12 fresh seeds) | L2 | `v3 ml_full` | 12/12 | `0.9685` | `0.0107` | `0.9458` | `0.9723` | `0.9628` | `92.2%` | `71.42` |
| `dev12` (12 fresh seeds) | L2 | `v4_pure` (exact maps) | 12/12 | `0.9874` | `0.0023` | `0.9831` | `0.9928` | `0.9794` | `100.0%` | `169.81` |
| `dev12` (12 fresh seeds) | L2 | **`v4_ml_full`** (12W / 0L) | 12/12 | **`0.9924`** | `0.0021` | `0.9881` | `0.9934` | `0.9908` | `95.0%` | `169.81` |
| `dev12` (12 fresh seeds) | L3 | Pre-event `rel_candidate` | 12/12 | `0.8067` | `0.0385` | `0.7281` | `0.8173` | `0.7909` | `96.6%` | `67.88` |
| `dev12` (12 fresh seeds) | L3 | `v3 ml_full` | 12/12 | `0.9608` | `0.0036` | `0.9560` | `0.9649` | `0.9547` | `95.8%` | `120.80` |
| `dev12` (12 fresh seeds) | L3 | `v4_pure` (exact maps) | 12/12 | `0.9815` | `0.0027` | `0.9766` | `0.9897` | `0.9693` | `100.0%` | `285.59` |
| `dev12` (12 fresh seeds) | L3 | **`v4_ml_full`** (12W / 0L) | 12/12 | **`0.9884`** | `0.0030` | `0.9820` | `0.9899` | `0.9861` | `97.3%` | `285.59` |
| **Fresh `v4` Holdout** (8 seeds) | **L2** | Archived `v3_sealed` | 8/8 | `0.9601` | `0.0218` | `0.9178` | `0.9661` | `0.9511` | `88.3%` | `71.42` |
| **Fresh `v4` Holdout** (8 seeds) | **L2** | `v4_pure` | 8/8 | `0.9871` | `0.0018` | `0.9847` | `0.9917` | `0.9801` | `100.0%` | `169.81` |
| **Fresh `v4` Holdout** (8 seeds) | **L2** | **`v4_ml`** (8W / 0L vs `v3`) | 8/8 | **`0.9904`** | `0.0036` | `0.9862` | `0.9918` | `0.9884` | `92.8%` | `169.81` |
| **Fresh `v4` Holdout** (6 seeds) | **L3** | Archived `v3_sealed` | 6/6 | `0.9646` | `0.0066` | `0.9538` | `0.9708` | `0.9554` | `94.6%` | `120.80` |
| **Fresh `v4` Holdout** (6 seeds) | **L3** | `v4_pure` | 6/6 | `0.9809` | `0.0043` | `0.9736` | `0.9875` | `0.9708` | `99.7%` | `285.59` |
| **Fresh `v4` Holdout** (6 seeds) | **L3** | **`v4_ml`** (5W / 1L vs `v3`) | 6/6 | **`0.9842`** | `0.0098` | `0.9649` | `0.9873` | `0.9795` | `90.7%` | `285.59` |

---

## 5. Governance, Provenance & Contribution Disclosure

- **Pre-Event Baseline vs. Hackathon Contributions**: Pre-event preparatory work established the frozen L1 projection solver (`src/titan_l1.py`), basic specimen-out L2/L3 baseline (`src/titan_extended.py`, `src/titan_reliable.py`, scoring `0.8738` L2 / `0.8067` L3 on `dev12`), and initial seed-split logging. **All core hackathon contributions** live in the isolated `tools/titan_next/` stack: (1) Fisher null-mode diagnosis & multi-lens Specimen-IN Au `{200}` Bragg anchoring with 4-pt aperture cubature, (2) `C1 = C2 = 0` aberration suppression & non-caustic spot-radius + `binning=1` probing, (3) public-image `DIRECT_8192` Fano/single-ray fallback detection, (4) `v4` 2-pass exact `NominalModel._maps()` (`A` + `B`) 64-pt QMC defect correction, (5) stabilized `_paraxial_map(eps_t=1e-6)` + blind ODE hash-floor accounting and 9-parameter global upstream current initializer, (6) the entire zero-leakage offline `NominalModel` ML pipeline (`ML-1/2/3` + offline OOF gating), and (7) the standalone zero-`sklearn` competition bundle (`submission_bundle/solve.py`) verified end-to-end against live HTTP servers under both `mlm3` and EDMORE-only `tem_twin3`.
- **Two-Stage Sealed Holdout Governance**: The `v3` bundle was validated once on the original 14-seed holdout (`final_holdout_validation.json`, L2 `0.9604`, L3 `0.9660`) and archived immutably under `outputs/titan_next/v3_sealed_submission_bundle/`. All `v4` physics and ML engineering used strictly `dev12` + `NominalModel` and was promoted only after beating `v3` head-to-head in a single shot on 14 brand-new untouched seeds (`protocol_v4.json`, disjoint from all 182 prior seen/dev/`v3`-holdout seeds), with zero post-holdout retuning.
- **AI-Assisted Engineering Disclosure**: AI coding assistance was used to accelerate diagnostic scripting, refactoring, test automation, and report generation under strict human-audited physics constraints, zero-leakage AST checks, and sealed holdout governance.
- **Reproducibility Seal**: Every code, model, and verification artifact is SHA-256 sealed in `outputs/titan_next/manifest.sha256.json`.
