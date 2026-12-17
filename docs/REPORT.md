# Titan 300 Column Reverse Engineering (`titan_next`) — R&D & Verification Report

- **Generated**: 2026-12-16 20:29 UTC
- **Scope**: Isolated `titan_next` stack (`tools/titan_next/`, `outputs/titan_next/`, `runs/titan_next/`). Public oracle / `ColumnClient` API only.
- **Phase 1 — Development (`dev12`)**: Excluded all **153** previously seen and reserved seeds; drew 12 fresh unseen L2 dev seeds (`[735, 696, 75, 898, 146, 513, 714, 105, 232, 404, 556, 42]`) and 12 fresh unseen L3 dev seeds (`[722, 259, 700, 551, 910, 412, 846, 53, 371, 698, 909, 944]`) while the 14 holdout seeds remained strictly sealed.
- **Phase 2 — One-Shot Blind Holdout Validation (Consumed & Frozen)**: Executed once on the 14 previously sealed holdout seeds (`held_out_L2` = `[428, 10, 195, 990, 841, 98, 579, 995]`, `held_out_L3` = `[831, 183, 284, 216, 799, 649]`) and archived in `final_holdout_validation.json`. Any future tuning must draw fresh seeds.
- **Phase 3 — Competition-Readiness & Real HTTP E2E Verification**: Verified official organiser CLI (`tools/titan_next/solve.py`), `ColumnClient(host, port)` URL parsing, full-acquisition billing (`acquisitions`, `images`, `seconds`), and posterior-consistent `identifiability` (`sigma_cal / prior_sigma`) against live HTTP `mlm3.column_oracle.server` across L1, L2, and L3.
- **Phase 4 — `v4` Physics + Exact-Map Defect Correction Upgrade & Fresh One-Shot 14-Seed Holdout (`protocol_v4.json`)**: Excluded all **182** prior seen, dev, and consumed `v3`-holdout seeds; locked 14 brand-new untouched holdout seeds (`L2` = `[852, 373, 519, 264, 393, 176, 633, 220]`, `L3` = `[938, 655, 379, 642, 941, 7]`), evaluated head-to-head against the immutable archived `v3` bundle (`outputs/titan_next/v3_sealed_submission_bundle/`), and promoted `v4` after decisive wins on both L2 (`0.9904` vs `0.9601`, 8/8) and L3 (`0.9842` vs `0.9646`, 5/6).

## 1. Root-Cause Physics Diagnosis (`v2`/`v3` + `v4` Breakthroughs)

1. **Global Axial-Shift Null Mode (`var = 0.974` in L2, `1.000` in L3)**: Without an observable anchored at known `sample.z`, all downstream `.z_mm` parameters shared a rigid-body translation degeneracy, trapping 11/33 L2 params and 15/52 L3 params in `coarse`/`not` (`0.49–0.76`).
2. **Hidden `DIRECT_8192` Monte Carlo Fallback**: When `oracle.py` polynomial `mapB` exceeded its `1.5 µm` residual limit (16/75 old L2 frames), it traced at most `8,192` rays scaled by `w = electrons / 8192` (`~70×`–`1700×`), causing Poisson centroid sigmas to underestimate true MC variance by ~10× (`20–35 µm` actual std). `detect_direct_fallback()` detects both sparse and medium-radius `DIRECT_8192` frames strictly from the public camera image via single-ray hit fraction plus interior adjacent-pixel Fano factor (`Var/Mean ~ 1+w` vs `~1` for POLY).
3. **`mapA` Polynomial Truncation Bias (`17–59 µm`)**: Leaving `C1=1, C2=1` with `gun_deflector=1.5` created large off-axis 4th/5th-order aberration and `dE²` intercepts in `mapA`. Setting `C1=0, C2=0` with safe `gun_deflector=0.70` (verified safe at `+3σ gun_deflector`) reduces `mapA` residual from `~55 µm` to `< 0.2 µm`.
4. **Specimen-IN Au `{200}` Bragg Anchoring & Spot Radius**: Extracting the 4-fold symmetric Au `{200}` Bragg satellites (scattering angle `2θ_B ≈ λ / 0.2039 nm`) blindly at `drive=0, C1=C2=0` and modeling finite-cone cubic aberration via exact 2nd-moment 4-point aperture cubature with analytic free-space drift (`src.z -> ap.z -> z_spec`) measures the exact `sample.z -> camera.z` transfer matrix at `SNR > 5,000:1`. Combining this with clean non-caustic spot-radius (`radius_um`, `0.01%–0.64%` physical accuracy) collapses L2 CRB `mean_s` by `> 8×`.
5. **L3 Current Crossover Barrier & Asymmetric Hysteresis Bounds**: Filtering near-crossover current frames (`log(I/I0) > 2.5`) and smoothly regularizing `-0.5*log(det(Ma)^2 + 1e-10)` removes the infinite `det(Ma)=0` branch wall; physical asymmetric hysteresis bounds (`lb=-1.125σ, ub=+2.8σ`) clear upper hysteresis bound hits.
6. **`v4` Iterative Exact `NominalModel._maps()` (`A` + `B`) 64-Point Quadrature Defect Correction**: Replacing single-ray Stage-2 predictions with a 2-pass exact polynomial-map (`A` + `B`) 64-point QMC quadrature defect correction plus IRLS `soft_l1` covariance eliminates 100% of remaining `2–12 µm` finite-aperture ray-vs-map bias.
7. **`v4` Stabilized `_paraxial_map(eps_x=1e-8, eps_t=1e-6)` + Blind ODE Hash-Floor Accounting**: Diagnosed an `emtwin.RaySim._paraxial_map` default `eps_t=1e-9` ODE step-size cancellation bug causing up to `18,138 µm/σ` Jacobian spikes on off-axis L3 `gun_deflector + C1/C2` rays. Stabilizing `_paraxial_map` to `eps_t=1e-6` restores $C^\infty$-smooth Jacobians while `predict_exact_maps()` blindly estimates per-row oracle `eps_t=1e-9` hash jitter (`hash_sig_xy`, `hash_rad_bad`) and adds it to Stage-2 noise floors.
8. **`v4` Global 9-Parameter Nonlinear Upstream Current Initializer + High-Sampling Schedule**: Solving `C1/C2/c2_aperture` globally on 70 exact current rows before Stage 1 (with `x_scale='jac'` and preserved `x0[up_idx]` during ML-1 warm-start merge) eliminates wrong-branch focal crossovers, while expanding the schedule to 236 images / `169.81` full eq (`5.66%` budget) on L2 and 445 images / `285.59` full eq (`9.52%` budget) on L3 pushes all 33/33 L2 and 52/52 L3 parameters into `well` identifiability.

## 2. Fresh 12-Seed Dev Stress-Test Results (Track A: L3, Track B: L2)

| Level | Arm | Frames | Conv | Total (fail=0) | Total (conv) | SD | Min | Accuracy | Interval | Coverage | Mean Well | Bound Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L2 | `rel_raw` | 75 | 12/12 | 0.8501 | 0.8501 | 0.0267 | 0.7961 | 0.8470 | 0.8547 | 0.947 | 22.0 | 0 |
| L2 | `rel_c3_only` | 75 | 12/12 | 0.8688 | 0.8688 | 0.0285 | 0.8133 | 0.8746 | 0.8602 | 0.957 | 22.0 | 0 |
| L2 | `rel_weighted` | 75 | 12/12 | 0.8738 | 0.8738 | 0.0244 | 0.8315 | 0.8887 | 0.8514 | 0.982 | 22.0 | 0 |
| L2 | `physics_v2` | 101 | 12/12 | 0.9582 | 0.9582 | 0.0303 | 0.8823 | 0.9665 | 0.9457 | 0.907 | 31.7 | 0 |
| L2 | `ablate_no_radius` | 101 | 12/12 | 0.8928 | 0.8928 | 0.0440 | 0.8025 | 0.8990 | 0.8834 | 0.750 | 30.7 | 0 |
| L2 | `ablate_no_au_no_rad` | 101 | 12/12 | 0.8202 | 0.8202 | 0.0334 | 0.7335 | 0.8040 | 0.8446 | 0.955 | 19.6 | 1 |
| L2 | `physics_v2_pure` | 101 | 12/12 | 0.9553 | 0.9553 | 0.0331 | 0.8705 | 0.9636 | 0.9428 | 0.904 | 31.7 | 0 |
| L2 | `ml_bias_only` | 101 | 12/12 | 0.9677 | 0.9677 | 0.0107 | 0.9441 | 0.9724 | 0.9607 | 0.957 | 32.5 | 0 |
| L2 | `ml_cal_only` | 101 | 12/12 | 0.9561 | 0.9561 | 0.0319 | 0.8775 | 0.9636 | 0.9449 | 0.871 | 31.7 | 0 |
| L2 | `ml_full` | 101 | 12/12 | 0.9685 | 0.9685 | 0.0107 | 0.9458 | 0.9723 | 0.9628 | 0.922 | 32.5 | 0 |
| L3 | `rel_candidate` | 96 | 12/12 | 0.8067 | 0.8067 | 0.0385 | 0.7281 | 0.8173 | 0.7909 | 0.966 | 27.4 | 9 |
| L3 | `physics_v2` | 153 | 12/12 | 0.9100 | 0.9100 | 0.0259 | 0.8646 | 0.9269 | 0.8848 | 0.708 | 45.9 | 1 |
| L3 | `ablate_no_radius` | 153 | 12/12 | 0.8941 | 0.8941 | 0.0247 | 0.8533 | 0.9036 | 0.8799 | 0.744 | 44.2 | 1 |
| L3 | `ablate_no_au_no_rad` | 153 | 12/12 | 0.8605 | 0.8605 | 0.0393 | 0.7645 | 0.8711 | 0.8446 | 0.947 | 34.3 | 0 |
| L3 | `physics_v2_pure` | 153 | 12/12 | 0.9100 | 0.9100 | 0.0259 | 0.8646 | 0.9269 | 0.8848 | 0.708 | 45.9 | 1 |
| L3 | `ml_bias_only` | 153 | 12/12 | 0.9432 | 0.9432 | 0.0121 | 0.9207 | 0.9526 | 0.9291 | 0.970 | 45.3 | 1 |
| L3 | `ml_cal_only` | 153 | 12/12 | 0.9213 | 0.9213 | 0.0229 | 0.8775 | 0.9269 | 0.9129 | 0.886 | 45.9 | 1 |
| L3 | `ml_full` | 153 | 12/12 | 0.9342 | 0.9342 | 0.0264 | 0.8610 | 0.9444 | 0.9187 | 0.954 | 46.0 | 0 |
| L3 v3 | `physics_v2` | 187 | 12/12 | 0.9172 | 0.9172 | 0.0262 | 0.8705 | 0.9355 | 0.8897 | 0.699 | 48.5 | 0 |
| L3 v3 | `physics_v2_pure` | 187 | 12/12 | 0.9172 | 0.9172 | 0.0262 | 0.8705 | 0.9355 | 0.8897 | 0.699 | 48.5 | 0 |
| L3 v3 | `ml_bias_only` | 187 | 12/12 | 0.9531 | 0.9531 | 0.0097 | 0.9309 | 0.9636 | 0.9374 | 0.954 | 48.0 | 1 |
| L3 v3 | `ml_cal_only` | 187 | 12/12 | 0.9281 | 0.9281 | 0.0219 | 0.8835 | 0.9355 | 0.9169 | 0.867 | 48.5 | 0 |
| L3 v3 | `ml_bias_cal` | 187 | 12/12 | 0.9563 | 0.9563 | 0.0110 | 0.9314 | 0.9636 | 0.9454 | 0.931 | 48.0 | 1 |
| L3 v3 | `ml_full` | 187 | 12/12 | 0.9608 | 0.9608 | 0.0036 | 0.9560 | 0.9649 | 0.9547 | 0.958 | 48.0 | 1 |
| L2 v4 | `v4_pure` | 236 | 12/12 | 0.9874 | 0.9874 | 0.0023 | 0.9831 | 0.9928 | 0.9794 | 1.000 | 33.0 | 0 |
| L2 v4 | `v4_cal_only` | 236 | 12/12 | 0.9911 | 0.9911 | 0.0048 | 0.9774 | 0.9928 | 0.9886 | 0.947 | 33.0 | 0 |
| L2 v4 | `v4_ml_full` | 236 | 12/12 | 0.9924 | 0.9924 | 0.0021 | 0.9881 | 0.9934 | 0.9908 | 0.950 | 33.0 | 0 |
| L3 v4 | `v4_pure` | 445 | 12/12 | 0.9815 | 0.9815 | 0.0027 | 0.9766 | 0.9897 | 0.9693 | 1.000 | 52.0 | 0 |
| L3 v4 | `v4_cal_only` | 445 | 12/12 | 0.9880 | 0.9880 | 0.0027 | 0.9823 | 0.9897 | 0.9856 | 0.982 | 52.0 | 0 |
| L3 v4 | `v4_ml_full` | 445 | 12/12 | 0.9884 | 0.9884 | 0.0030 | 0.9820 | 0.9899 | 0.9861 | 0.973 | 52.0 | 0 |

## 3. L2 2×2 Isolation Factorial Ablation (`C1/C2=0` × `gun drive 1.1`)

Evaluated on fresh unseen L2 dev seeds `[735, 696, 75, 898]` (75 frames/arm):

| Arm | Mean Total | Mean Valid Centroids | Mean Coverage |
|---|---:|---:|---:|
| `original` | 0.8321 | 75.00 | 0.864 |
| `C1_C2_only` | 0.8649 | 75.00 | 0.970 |
| `drive_only` | 0.8513 | 75.00 | 0.886 |
| `both` | 0.8636 | 75.00 | 0.955 |

- Primary (`both - original`): `+0.03151` | `C1_C2_only - orig`: `+0.03279` | `drive_only - orig`: `+0.01924` | Interaction: `-0.02052`.

## 4. Track C: Zero-Leakage Physics-Informed ML Paired Ablation

All ML models were trained **strictly offline** on synthetic columns sampled from the public prior on `NominalModel(level)` (zero `ColumnOracle(seed)` calls), and evaluated on the **exact same `measurements.json`** as pure `physics_v2_pure`.

### L2 v2/v3 (101f) Paired ML Deltas vs Pure Physics (`n = 12`)
- Offline training: `160` ray-synthetic columns (WarmStarter val RMSE=`0.5485` $\sigma_{\text{prior}}$, $R^2$=`0.6769`), `10` full-camera prior columns (DiscrepancySurrogate OOF-gated `30` frames; ScoreOptimalCalibrator OOF interval `0.95701` -> `0.95322`).

| ML Arm | Mean Δ Total | Mean Δ Accuracy | Mean Δ Interval | Mean Δ nfev | Wins / Losses |
|---|---:|---:|---:|---:|---:|
| `ml_bias_only` | +0.01248 | +0.00885 | +0.01792 | +0.75 | 10 / 2 |
| `ml_cal_only` | +0.00085 | +0.00000 | +0.00212 | +0.00 | 8 / 4 |
| `ml_full` | +0.01321 | +0.00871 | +0.01996 | -3.83 | 11 / 1 |

### L3 v2 (153f) Paired ML Deltas vs Pure Physics (`n = 12`)
- Offline training: `120` ray-synthetic columns (WarmStarter val RMSE=`0.7266` $\sigma_{\text{prior}}$, $R^2$=`0.3791`), `9` full-camera prior columns (DiscrepancySurrogate OOF-gated `48` frames; ScoreOptimalCalibrator OOF interval `0.86991` -> `0.90506`).

| ML Arm | Mean Δ Total | Mean Δ Accuracy | Mean Δ Interval | Mean Δ nfev | Wins / Losses |
|---|---:|---:|---:|---:|---:|
| `ml_bias_only` | +0.03314 | +0.02570 | +0.04429 | +0.58 | 11 / 1 |
| `ml_cal_only` | +0.01124 | +0.00000 | +0.02811 | +0.00 | 10 / 2 |
| `ml_full` | +0.02410 | +0.01757 | +0.03390 | +1.58 | 10 / 2 |

### L3 v3 (187f) Paired ML Deltas vs Pure Physics (`n = 12`)
- Offline training: `240` ray-synthetic columns (WarmStarter val RMSE=`0.5872` $\sigma_{\text{prior}}$, $R^2$=`0.5891`), `12` full-camera prior columns (DiscrepancySurrogate OOF-gated `70` frames; ScoreOptimalCalibrator OOF interval `0.89309` -> `0.92378`; Post-ML-2 OOF interval `0.94793` -> `0.95422` (cov `0.9952` -> `0.9375`)).

| ML Arm | Mean Δ Total | Mean Δ Accuracy | Mean Δ Interval | Mean Δ nfev | Wins / Losses |
|---|---:|---:|---:|---:|---:|
| `ml_bias_only` | +0.03589 | +0.02805 | +0.04765 | -0.58 | 11 / 1 |
| `ml_cal_only` | +0.01087 | +0.00000 | +0.02718 | +0.00 | 10 / 2 |
| `ml_bias_cal` | +0.03909 | +0.02805 | +0.05566 | -0.58 | 12 / 0 |
| `ml_full` | +0.04362 | +0.02939 | +0.06497 | -5.83 | 12 / 0 |

### L2 v4 (236f) Paired ML Deltas vs `v4_pure` Physics (`n = 12`)
- Offline training: `240` ray-synthetic columns (WarmStarter val RMSE=`0.4167` $\sigma_{\text{prior}}$, $R^2$=`0.8121`), `14` full-camera prior columns (post-exact-map DiscrepancySurrogate OOF-gated `2` frames; ScoreOptimalCalibrator LOCO-CV interval `0.97888` -> `0.98986` [cov `1.0` -> `0.9632`]; Post-ML-2 OOF interval `0.97887` -> `0.98989`).

| ML Arm | Mean Total | Mean Δ Total | Mean Δ Accuracy | Mean Δ Interval | Wins / Losses |
|---|---:|---:|---:|---:|---:|
| `v4_cal_only` | 0.9911 | +0.00369 | +0.00000 | +0.00923 | 11 / 1 |
| `v4_ml_full` | 0.9924 | +0.00494 | +0.00060 | +0.01145 | 12 / 0 |

### L3 v4 (445f) Paired ML Deltas vs `v4_pure` Physics (`n = 12`)
- Offline training: `240` ray-synthetic columns (WarmStarter val RMSE=`0.5433` $\sigma_{\text{prior}}$, $R^2$=`0.6391`), `14` full-camera prior columns (post-exact-map DiscrepancySurrogate OOF-gated `2` frames; ScoreOptimalCalibrator LOCO-CV interval `0.97109` -> `0.98441` [cov `1.0` -> `0.9519`]; Post-ML-2 OOF interval `0.97166` -> `0.98423`).

| ML Arm | Mean Total | Mean Δ Total | Mean Δ Accuracy | Mean Δ Interval | Wins / Losses |
|---|---:|---:|---:|---:|---:|
| `v4_cal_only` | 0.9880 | +0.00651 | +0.00000 | +0.01627 | 12 / 0 |
| `v4_ml_full` | 0.9884 | +0.00684 | +0.00018 | +0.01682 | 12 / 0 |

## 4b. Per-Seed Breakdown on Fresh Unseen Dev Cohorts

### L2 (`dev12`, n=12)

| Seed | `rel_raw` | `rel_weighted` | `no_au_no_rad` | `no_radius` | `physics_v2` | `ml_bias_only` | `ml_full` | Δ(`ml_full - rel_w`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 735 | 0.8482 | 0.8749 | 0.7984 | 0.9329 | 0.9765 | 0.9766 | 0.9777 | +0.1028 |
| 696 | 0.8460 | 0.8786 | 0.8233 | 0.8879 | 0.9655 | 0.9741 | 0.9735 | +0.0949 |
| 75 | 0.8784 | 0.9059 | 0.8642 | 0.8429 | 0.9532 | 0.9597 | 0.9588 | +0.0529 |
| 898 | 0.8817 | 0.9071 | 0.8302 | 0.9032 | 0.9674 | 0.9724 | 0.9737 | +0.0666 |
| 146 | 0.8696 | 0.8778 | 0.8359 | 0.9221 | 0.9777 | 0.9790 | 0.9802 | +0.1024 |
| 513 | 0.8569 | 0.8817 | 0.8367 | 0.9170 | 0.9776 | 0.9744 | 0.9755 | +0.0938 |
| 714 | 0.7961 | 0.8315 | 0.8424 | 0.9248 | 0.9729 | 0.9734 | 0.9742 | +0.1427 |
| 105 | 0.8520 | 0.8631 | 0.8226 | 0.9097 | 0.9777 | 0.9761 | 0.9774 | +0.1143 |
| 232 | 0.8747 | 0.8977 | 0.7911 | 0.9298 | 0.9702 | 0.9617 | 0.9635 | +0.0657 |
| 404 | 0.8155 | 0.8417 | 0.8256 | 0.9137 | 0.9663 | 0.9675 | 0.9666 | +0.1249 |
| 556 | 0.8599 | 0.8788 | 0.8389 | 0.8025 | 0.9106 | 0.9441 | 0.9458 | +0.0670 |
| 42 | 0.8220 | 0.8464 | 0.7335 | 0.8267 | 0.8823 | 0.9541 | 0.9549 | +0.1085 |

### L3 (`dev12` v2 153f vs v3 187f, n=12)

| Seed | `rel_cand` | `v2 phys` | `v2 ml_bias` | `v3 phys` | `v3 ml_bias` | `v3 ml_bias_cal` | `v3 ml_full` | Δ(`v3 best - v2`) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 722 | 0.7765 | 0.8717 | 0.9207 | 0.9091 | 0.9309 | 0.9314 | 0.9655 | +0.0449 |
| 259 | 0.7798 | 0.8930 | 0.9568 | 0.8904 | 0.9664 | 0.9709 | 0.9561 | -0.0008 |
| 700 | 0.7696 | 0.9276 | 0.9568 | 0.9513 | 0.9577 | 0.9626 | 0.9620 | +0.0052 |
| 551 | 0.8336 | 0.9149 | 0.9402 | 0.9271 | 0.9365 | 0.9375 | 0.9626 | +0.0224 |
| 910 | 0.8678 | 0.9391 | 0.9456 | 0.9342 | 0.9571 | 0.9618 | 0.9622 | +0.0165 |
| 412 | 0.8232 | 0.9121 | 0.9483 | 0.9310 | 0.9586 | 0.9636 | 0.9634 | +0.0152 |
| 846 | 0.8400 | 0.9376 | 0.9469 | 0.9569 | 0.9558 | 0.9593 | 0.9590 | +0.0121 |
| 53 | 0.8293 | 0.9038 | 0.9480 | 0.9209 | 0.9544 | 0.9575 | 0.9573 | +0.0093 |
| 371 | 0.7957 | 0.9292 | 0.9477 | 0.9230 | 0.9545 | 0.9549 | 0.9673 | +0.0196 |
| 698 | 0.8048 | 0.9376 | 0.9243 | 0.9091 | 0.9544 | 0.9594 | 0.9594 | +0.0352 |
| 909 | 0.7281 | 0.8893 | 0.9529 | 0.8829 | 0.9572 | 0.9591 | 0.9591 | +0.0062 |
| 944 | 0.8323 | 0.8646 | 0.9299 | 0.8705 | 0.9535 | 0.9575 | 0.9560 | +0.0260 |

## 5. One-Shot Final Blind Holdout Validation (14 Untouched Seeds: 8 L2 + 6 L3)

- **Executed**: 2026-12-16 05:37 UTC via frozen `tools/titan_next/client.py` (`ml_mode='auto'` -> `ml_full`) through a public-API-only blind proxy.

| Level | Arm | n | Conv | Mean Total | Median | SD | Min | Max | Accuracy | Interval | Coverage | Mean Well | Total Not | Bound Hits |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L2 | `physics_v2_pure` | 8 | 8/8 | 0.9361 | 0.9431 | 0.0367 | 0.8829 | 0.9723 | 0.9479 | 0.9184 | 0.780 | 31.88 | 0 | 0 |
| L2 | `ml_full` | 8 | 8/8 | 0.9604 | 0.9703 | 0.0235 | 0.9163 | 0.9792 | 0.9666 | 0.9510 | 0.860 | 32.62 | 0 | 0 |
| L3 | `physics_v2_pure` | 6 | 6/6 | 0.9369 | 0.9386 | 0.0222 | 0.9106 | 0.9641 | 0.9489 | 0.9187 | 0.817 | 48.33 | 0 | 0 |
| L3 | `ml_full` | 6 | 6/6 | 0.9660 | 0.9663 | 0.0087 | 0.9527 | 0.9775 | 0.9730 | 0.9554 | 0.981 | 47.17 | 0 | 0 |

| Level | Seed | Frames | `physics_v2_pure` | `ml_full` | Δ(`ml - pure`) | Accuracy | Interval | Coverage | Well/Coarse/Not | nfev |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| L2 | 428 | 101 | 0.9723 | 0.9792 | +0.00693 | 0.9888 | 0.9648 | 1.000 | 33/0/0 | 22 |
| L2 | 10 | 101 | 0.9677 | 0.9710 | +0.00334 | 0.9718 | 0.9699 | 0.970 | 33/0/0 | 26 |
| L2 | 195 | 101 | 0.9673 | 0.9787 | +0.01138 | 0.9868 | 0.9664 | 1.000 | 32/1/0 | 29 |
| L2 | 990 | 101 | 0.8965 | 0.9585 | +0.06201 | 0.9559 | 0.9623 | 0.849 | 32/1/0 | 38 |
| L2 | 841 | 101 | 0.9679 | 0.9770 | +0.00914 | 0.9847 | 0.9655 | 1.000 | 32/1/0 | 29 |
| L2 | 98 | 101 | 0.9190 | 0.9163 | -0.00268 | 0.9321 | 0.8926 | 0.515 | 33/0/0 | 28 |
| L2 | 579 | 101 | 0.8829 | 0.9327 | +0.04982 | 0.9418 | 0.9191 | 0.545 | 33/0/0 | 26 |
| L2 | 995 | 99 | 0.9156 | 0.9695 | +0.05389 | 0.9709 | 0.9674 | 1.000 | 33/0/0 | 39 |
| L3 | 831 | 187 | 0.9106 | 0.9659 | +0.05532 | 0.9722 | 0.9564 | 1.000 | 46/6/0 | 42 |
| L3 | 183 | 187 | 0.9641 | 0.9607 | -0.00340 | 0.9720 | 0.9436 | 0.904 | 50/2/0 | 47 |
| L3 | 284 | 187 | 0.9165 | 0.9775 | +0.06096 | 0.9884 | 0.9611 | 1.000 | 47/5/0 | 29 |
| L3 | 216 | 187 | 0.9253 | 0.9666 | +0.04133 | 0.9717 | 0.9589 | 1.000 | 47/5/0 | 45 |
| L3 | 799 | 187 | 0.9527 | 0.9724 | +0.01968 | 0.9794 | 0.9618 | 1.000 | 47/5/0 | 40 |
| L3 | 649 | 187 | 0.9520 | 0.9527 | +0.00073 | 0.9544 | 0.9503 | 0.981 | 46/6/0 | 49 |

## 5b. One-Shot `v4` Final Blind Holdout Validation (`protocol_v4.json`: 14 Brand-New Untouched Seeds, Head-to-Head vs Archived `v3`)

- **Executed**: 2026-12-16 19:42:52 UTC once on 14 previously untouched seeds strictly disjoint from all 182 prior seen, `dev12`, and consumed `v3`-holdout seeds, comparing promoted `v4` (`v4_ml` and `v4_pure`) head-to-head against the immutable archived `v3` bundle (`v3_sealed`).

| Level | Arm | n | Conv | Mean Total | SD | Min | Max | Accuracy | Interval | Coverage | Full Acq (/3000) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| L2 | `v3_sealed` | 8 | 8/8 | 0.9601 | 0.0218 | 0.9178 | 0.9798 | 0.9661 | 0.9511 | 0.883 | 71.42 |
| L2 | `v4_pure` | 8 | 8/8 | 0.9871 | 0.0018 | 0.9847 | 0.9899 | 0.9917 | 0.9801 | 1.000 | 169.81 |
| L2 | `v4_ml` | 8 | 8/8 | 0.9904 | 0.0036 | 0.9862 | 0.9949 | 0.9918 | 0.9884 | 0.928 | 169.81 |
| L3 | `v3_sealed` | 6 | 6/6 | 0.9646 | 0.0066 | 0.9538 | 0.9709 | 0.9708 | 0.9554 | 0.946 | 120.80 |
| L3 | `v4_pure` | 6 | 6/6 | 0.9809 | 0.0043 | 0.9736 | 0.9850 | 0.9875 | 0.9708 | 0.997 | 285.59 |
| L3 | `v4_ml` | 6 | 6/6 | 0.9842 | 0.0098 | 0.9649 | 0.9908 | 0.9873 | 0.9795 | 0.907 | 285.59 |

| Level | Seed | `v3_sealed` | `v4_pure` | `v4_ml` | Δ(`v4_ml - v3`) | Accuracy | Interval | Coverage | Well/Coarse/Not |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| L2 | 852 | 0.9748 | 0.9899 | 0.9949 | +0.02009 | 0.9963 | 0.9927 | 1.000 | 33/0/0 |
| L2 | 373 | 0.9369 | 0.9887 | 0.9938 | +0.05691 | 0.9944 | 0.9929 | 0.970 | 33/0/0 |
| L2 | 519 | 0.9798 | 0.9880 | 0.9934 | +0.01358 | 0.9939 | 0.9925 | 1.000 | 33/0/0 |
| L2 | 264 | 0.9699 | 0.9847 | 0.9879 | +0.01807 | 0.9888 | 0.9868 | 0.818 | 33/0/0 |
| L2 | 393 | 0.9178 | 0.9860 | 0.9862 | +0.06845 | 0.9896 | 0.9812 | 0.879 | 33/0/0 |
| L2 | 176 | 0.9770 | 0.9858 | 0.9875 | +0.01053 | 0.9898 | 0.9841 | 0.939 | 33/0/0 |
| L2 | 633 | 0.9651 | 0.9877 | 0.9927 | +0.02752 | 0.9924 | 0.9931 | 0.970 | 33/0/0 |
| L2 | 220 | 0.9593 | 0.9855 | 0.9869 | +0.02764 | 0.9889 | 0.9839 | 0.849 | 33/0/0 |
| L3 | 938 | 0.9709 | 0.9736 | 0.9649 | -0.00601 | 0.9758 | 0.9487 | 0.712 | 52/0/0 |
| L3 | 655 | 0.9680 | 0.9850 | 0.9891 | +0.02104 | 0.9924 | 0.9841 | 0.962 | 52/0/0 |
| L3 | 379 | 0.9650 | 0.9840 | 0.9908 | +0.02574 | 0.9929 | 0.9875 | 0.942 | 52/0/0 |
| L3 | 642 | 0.9698 | 0.9818 | 0.9888 | +0.01902 | 0.9904 | 0.9864 | 0.981 | 52/0/0 |
| L3 | 941 | 0.9601 | 0.9779 | 0.9829 | +0.02284 | 0.9830 | 0.9828 | 0.885 | 52/0/0 |
| L3 | 7 | 0.9538 | 0.9828 | 0.9885 | +0.03474 | 0.9893 | 0.9873 | 0.962 | 52/0/0 |

## 6. Competition-Readiness & Real HTTP Server End-to-End Verification (L1 / L2 / L3)

- **Executed**: 2026-12-16 09:12:38 UTC against live local HTTP `mlm3.column_oracle.server (local external/verified EDMORE v0.4.2; upstream budget_used sync also unit-tested)`.
- **Official CLI**: `python tools/titan_next/solve.py --level <L1|L2|L3> --seed <secret> --url http://127.0.0.1:8790 --out <L>_<secret>.json --team "<team>"`
- **Fixes Verified**: (1) `solve.py` official CLI + `ColumnClient(host, port)` URL parsing; (2) official full-acquisition billing (`acquisitions = round(budget_used, 3)`, `images`, `seconds`, syncing server `budget_used` when present); (3) posterior-consistent `identifiability` classified strictly from submitted `sigma_cal / prior_sigma` (`< 0.10` well, `0.10-0.50` coarse, `>= 0.50` not).

| Level | Seed | Images | Full Acq (/3000) | Wall Time (/5400 s) | Server Match | Total | Accuracy | Interval | Coverage | Well/Coarse/Not | ID Mismatches |
|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|---|---:|
| L1 | 3 | 59 | 41.719 | 43.20 | yes | 0.9888 | 0.9958 | 0.9782 | 1.000 | 18/0/0 | 0 |
| L2 | 3 | 101 | 71.418 | 108.38 | yes | 0.9774 | 0.9868 | 0.9634 | 1.000 | 28/5/0 | 0 |
| L3 | 3 | 187 | 120.801 | 236.44 | yes | 0.9558 | 0.9572 | 0.9538 | 1.000 | 42/10/0 | 0 |

- **Frozen Holdout Identifiability Audit (read-only; scores unchanged)**: Reclassifying the 14 frozen holdout `ml_full` submissions by submitted `sigma_cal / prior_sigma` shifts L2 (32/264 instances: 261->231 well, 3->33 coarse, 0 not) and L3 (18/312 instances: 283->265 well, 29->47 coarse, 0 not). All new `solve.py` / `client.py` / `physics.py` outputs emit posterior-consistent verdicts directly with 0 mismatches.

## 6b. Standalone Zero-`sklearn` Bundle & EDMORE-Only (`tem_twin3`) Verification

- **Executed**: 2026-12-16 20:29:03 UTC from a detached copy of `tools/titan_next/submission_bundle/` outside the repository using clean venv `runs/titan_next/clean_venv/bin/python` (`scikit-learn` NOT installed; only `numpy`, `scipy`, `numba`, `pyyaml`).
- **Modes Verified**: EDMORE-only (`tem_twin3`, no `MLM3_Challenges` on `PYTHONPATH`) across L1/L2/L3 + `mlm3` mode on L1, all against live HTTP `column_oracle.server`.

| Mode | Level | Seed | Images | Full Acq (/3000) | Wall Time (s) | Total | Accuracy | Interval | Coverage | Well/Coarse/Not | ID Mismatches |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `mlm3` | L1 | 3 | 59 | 41.719 | 64.24 | 0.9888 | 0.9958 | 0.9782 | 1.000 | 18/0/0 | 0 |
| `tem_twin3_only` | L1 | 3 | 59 | 41.719 | 64.29 | 0.9888 | 0.9958 | 0.9782 | 1.000 | 18/0/0 | 0 |
| `tem_twin3_only` | L2 | 3 | 236 | 169.806 | 390.01 | 0.9950 | 0.9968 | 0.9923 | 1.000 | 33/0/0 | 0 |
| `tem_twin3_only` | L3 | 3 | 445 | 285.594 | 922.93 | 0.9840 | 0.9860 | 0.9810 | 0.981 | 52/0/0 | 0 |

## 7. Reproducibility & SHA-256 Artifact Seal

| File | SHA-256 |
|---|---|
| `tools/titan_next/ablate_l2_2x2.py` | `508e696424e26d680f0130ca783fb60afbe42a99b12e079b995f051964018493` |
| `tools/titan_next/bench.py` | `060e69a69ffa3a8e28ffdda5e33ab50522a759c54aa579caaf9beed5d7e867b4` |
| `tools/titan_next/build_submission_bundle.py` | `4d7f3112a7c017aade5c119b4a6bde7a6108b994743675ada5b411e3c1024c0f` |
| `tools/titan_next/client.py` | `6496dd63750de6d8737fe2c0d167b858cb9ffb11de36b3e5cf04b6f24dd3937e` |
| `tools/titan_next/l1_solver.py` | `d193b86d22b823a50f55cfa67a4e88951208413930ff596c1bb30acb775eba0f` |
| `tools/titan_next/ml_module.py` | `5786c818430e82a59c618678d3d4ef2e4422e70f1c38708904fdbe7494c98cde` |
| `tools/titan_next/oracle_compat.py` | `847697a124bf25131827bdee0298900513175a216d4b7273022d7cf2135f19e0` |
| `tools/titan_next/physics.py` | `2abeb704a44fcb3e6a73d0df2c5a461bb798cde2cf6dd2d1e467ce8e63af329a` |
| `tools/titan_next/protocol.py` | `ea32b0f369233e1604daa1d45a1f79c0c0a3648098e53041e37b3f8b9c4a5ac1` |
| `tools/titan_next/report.py` | `4711828e6487a4dbea24cf6f62fce63d54afc5b8ab4ed8951597db4570ceb896` |
| `tools/titan_next/run_final_holdout.py` | `d66808c316a6b4c27691ae4e113b4c3a5e21acbb39c5c58c551d7db45de38060` |
| `tools/titan_next/run_v4_dev12.py` | `71319582d79175beba999c887c0aa6f53a36de10b7fa01967d8a2056f43c3bd5` |
| `tools/titan_next/run_v4_holdout.py` | `07bac1e919cd538e33da12e514afe2dec7a7ff81a89562ac22a0190d448907bd` |
| `tools/titan_next/run_v4_ml_ablation.py` | `2b76c5f35af9146b1bb3d6259953c88f1386c4f46a1b42cc2128225aa6477cd2` |
| `tools/titan_next/run_v4_pilot.py` | `36607f6ffbbc13d3fcd54a1cf47e85c93ab82bcfe285c39664d87392e9c32224` |
| `tools/titan_next/solve.py` | `278d68a606a73b38393ffb6c9b3a09e1dd2ac8296d545a78eca3c6d169109168` |
| `tools/titan_next/test_titan_next.py` | `7694968262d7fe095e8a8eb0ae8f5e85d6ea7beaaa61f5bdb5cebfe3c223b215` |
| `tools/titan_next/verify_standalone_bundle.py` | `579c7fa501c2e5fde2d6fde242b1c98b50151478a48197cb8953f2d3c6f74b08` |
| `outputs/titan_next/models/ml_L2.json` | `62c68816dd447ca51033e8e362b58d07bb98a758b8e525f8f528f43f295af269` |
| `outputs/titan_next/models/ml_L3.json` | `8f33b77f31dd4366115642ef6d14a66d855cd6fb733a1135c2294c9d96ff7e6b` |
| `outputs/titan_next/models/ml_v4_L2.json` | `62c68816dd447ca51033e8e362b58d07bb98a758b8e525f8f528f43f295af269` |
| `outputs/titan_next/models/ml_v4_L3.json` | `8f33b77f31dd4366115642ef6d14a66d855cd6fb733a1135c2294c9d96ff7e6b` |
| `outputs/titan_next/models/v2_archive_ml_L3.json` | `c29227559ad8740d8f58d8013352fa2c7f0ea10a3a5c83e02d16234f3de2cd6e` |
| `outputs/titan_next/protocol.json` | `7666450f9dfdf63c0bb2b592a2753bdb0ada063fb516d6c7b7c640c6594ae31c` |
| `outputs/titan_next/protocol_v4.json` | `ad6be0417843c7d71564297e44036836bc3c72fecb894ab089b08b21dbdb6c18` |
| `outputs/titan_next/final_holdout_validation.json` | `fcf4f0640ae0f30438b4fdff88409a342f4757d39a80e220f36128392cb56c61` |
| `outputs/titan_next/v4_pure_dev12_L2.json` | `154741e4f41fdb9577154ef3689ea9475d4ea599289f857156e7df3e610a4a84` |
| `outputs/titan_next/v4_pure_dev12_L3.json` | `bd2cd40424ade0470e3d2b39cde781bf2412eb5ae6826324d731fc7d5929e842` |
| `outputs/titan_next/v4_ml_paired_dev12_L2.json` | `c996a9f63d450d19db5527a6194926c1eee87df2cbb4cbc9ae3d7423807e11ee` |
| `outputs/titan_next/v4_ml_paired_dev12_L3.json` | `bbc48894e2cf9b91bdc84732bd027eaa06e5c7b9d28f74ec7778755e2153899d` |
| `outputs/titan_next/v4_holdout_validation.json` | `b2df9e09cde29e3b444f1bbd963021b24bdd151bc7dac429509b04c69279c983` |
| `outputs/titan_next/http_e2e_verification.json` | `cf07826258b7f2cbd86f2b24b347f4049e18aac365dd6b2e96dfa5b89180ee30` |
| `outputs/titan_next/standalone_bundle_verification.json` | `bc9a1b49244386b40ba0914d88630b826c8d2127e4c5a687d4c544ea431cfaf1` |
| `outputs/titan_next/ABSTRACT.md` | `4c0b92bdb9f4e8b7159e5d451efb5bdd4934ebf60dd3b97855342f206be8dff0` |
| `outputs/titan_next/SUMMARY.md` | `997627c9e316ffd2b8444ac652e8e48452cdf9cec1423aa192881a3603ae3def` |
| `outputs/titan_next/VIDEO_SCRIPT.md` | `fdab3b4f435e1bc6cbbe976507a3320c427780c10dc7f6ff5dd7479356dc168d` |
| `outputs/titan_next/TITAN300_DEMO_V4.mp4` | `a8b0c53213ce62ad9bb86d122254d2ef103a1ae7f6e3419b3ea55c1281a59680` |
| `outputs/titan_next/TITAN300_DEMO_V4.sha256` | `7796b5a2b67afdb1ff6947f301c5d9e9cb4af2407fb4becdf25def6ed5deb646` |
| `tools/titan_next/submission_bundle/bundle_manifest.sha256.json` | `ec731f7c4555fb1e742b69d98ae360e13eccd6a7aa42b713fa610d2fd0c95545` |

