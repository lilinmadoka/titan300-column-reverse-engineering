# Challenge 2.4 (Titan 300 Column Reverse Engineering) — Final Demo Video Script & Timeline

- **Deliverable**: `TITAN300_DEMO_V4.mp4` (`1920x1080`, `30 fps`, H.264 High `yuv420p` + AAC-LC `48 kHz` stereo, `10.19 MB`)
- **Duration**: **`02:16.07`** (`136.07 s`, `4,082` frames)
- **Narration**: `en-US-AndrewMultilingualNeural`, natural academic pace (`rate=+0%`, `atempo=1.0`, zero post-hoc speedup, `-16 LUFS` target / `-19.1 dB` measured mean, `-4.4 dB` peak)
- **SHA-256**: `a8b0c53213ce62ad9bb86d122254d2ef103a1ae7f6e3419b3ea55c1281a59680`
- **Generation Scripts**: `extract_video_data.py`, `build_narration.py`, `render_demo_video.py` (all figures rendered strictly from real `NominalModel` / `ColumnOracle` simulator images and verified benchmark JSONs)

---

## Act 1 `[00:00.00 – 00:21.92]` — Problem Formulation & Same-Cohort Local Holdout Outcomes

- **Visuals**: Fig. 1a: Titan 300 physical column schematic (`z = 0 -> 2033 mm`, 9 lenses, 5 deflectors, C2 aperture, hysteresis; 52 hidden parameters + `1σ` uncertainties scored on `±2σ` Gneiting–Raftery intervals). Fig. 1b: Strictly same-cohort local simulator holdout progression (`Archived v3 -> v4 Pure Physics -> v4 + Offline ML`) for L2 (`n=8`) and L3 (`n=6`), plus L1 HTTP reference (`0.9888`), explicitly labeled `Local simulator holdout · official metric (organizers evaluate on secret seeds)` and `< 10% budget (9.52%)`.
- **Beat 1a `[00:00.55 – 00:10.16]`**:
  > "In Challenge two-point-four, we infer fifty-two hidden Titan three-hundred optical parameters and one-sigma uncertainties strictly from public camera images."
- **Beat 1b `[00:10.51 – 00:21.57]`**:
  > "On fourteen untouched local holdout columns under the official metric, version-four reaches point-nine-nine-zero on L2 and point-nine-eight-four on L3 under ten percent budget."

## Act 2 `[00:21.92 – 00:43.55]` — Physics Diagnosis I: Axial Null Mode & Simulated Au `{200}` Diffraction

- **Visuals**: Fig. 2a: Public `NominalModel` Fisher axial-covariance eigenspectrum showing the unit-variance rigid-body axial translation null mode (`1.000 -> 0.084`, `11.8x` reduction once Specimen-IN Au `{200}` Bragg vectors + non-caustic spot radii are added). Fig. 2b: Real simulated Au `[001]` `{200}` diffraction frame from `NominalModel('L3')` (`28 µm/px`, `C1 = C2 = 0`, 5 sub-pixel localized spots, `SNR > 5,000:1`) with scattering angle equation `2θ_B ≈ λ / d_200`.
- **Beat 2a `[00:22.22 – 00:31.70]`**:
  > "Fisher analysis on the public nominal model explains why specimen-out scans stall: downstream lenses share a unit-variance axial translation null mode."
- **Beat 2b `[00:32.05 – 00:43.20]`**:
  > "Inserting the simulated gold crystal with C1 and C2 off yields four-fold two-hundred Bragg satellites, collapsing axial variance nearly twelve-fold alongside spot radii."

## Act 3 `[00:43.55 – 00:68.72]` — Physics Diagnosis II: `DIRECT_8192` Detection, ODE Bug & Exact-Map Defect Correction

- **Visuals**: Fig. 3a: Side-by-side public camera frames (`POLY` vs hidden `DIRECT_8192` Monte Carlo fallback) and pixel histogram showing the `1·w` single-ray peak (`65.6%`) and interior Fano factor (`16.3` vs `2.5`). Fig. 3b: `emtwin.RaySim._paraxial_map` step-size cancellation trace (`eps_t = 1e-9` producing `3,258 µm/σ` derivative spikes on the diagnostic scan and up to `18,138 µm/σ` on off-axis L3 rays vs smooth `eps_t = 1e-6`), paired with 2-pass 64-point QMC exact `A+B` defect correction lifting `dev12` pure physics to `L2 = 0.9874`, `L3 = 0.9815`.
- **Beat 3a `[00:43.85 – 00:54.40]`**:
  > "We also fix two simulator pathologies blindly: detecting eight-thousand-ray Monte Carlo fallbacks from single-ray pixel peaks, and repairing a paraxial-map ODE bug."
- **Beat 3b `[00:54.75 – 00:68.37]`**:
  > "Raising epsilon-t to ten-to-the-minus-six removes three-thousand-micron-per-sigma spikes, and sixty-four-point exact-map defect correction lifts pure physics to point-nine-eight-seven on L2 and point-nine-eight-two on L3."

## Act 4 `[00:68.72 – 00:91.12]` — Zero-Leakage Offline `NominalModel` ML & `dev12` Paired Ablation

- **Visuals**: Fig. 4a: Zero-leakage offline ML architecture diagram (100% synthetic prior draws on `NominalModel`, zero `ColumnOracle` calls, pure-NumPy runtime: ML-1 Warm-Starter, OOF-gated 2-frame ML-2 Residual Surrogate, LOCO-CV `±2σ` Winkler ML-3 Calibrator). Fig. 4b: Paired per-seed ablation trajectories across 24 unseen `dev12` columns (`L2: 0.8738 -> 0.9874 -> 0.9924`, `12/12` wins; `L3: 0.8067 -> 0.9815 -> 0.9884`, `12/12` wins, `+0.1817` over pre-event baseline).
- **Beat 4a `[00:69.02 – 00:79.92]`**:
  > "Without calling ColumnOracle, we train three pure-NumPy models offline on NominalModel priors: a warm-starter, a two-frame residual model, and a two-sigma interval calibrator."
- **Beat 4b `[00:80.27 – 00:90.77]`**:
  > "Across twenty-four unseen development columns, version-four plus ML improves every seed, reaching point-nine-nine-two on L2 and point-nine-eight-eight on L3."

## Act 5 `[00:91.12 – 01:58.93]` — Full-Screen Same-Cohort Local Holdout Spotlight & 52-Parameter Profile

- **Stage 5a `[01:31.12 – 01:48.45]` (`~17.3 s` full-screen hero spotlight)**: Large three-stage same-cohort holdout progression for L3 (`n=6`: `v3 0.9646 -> v4 pure 0.9809 (+0.0163) -> v4+ML 0.9842 (+0.0033)`, `5/6` wins, `52/52 well`, `285.6/3,000 acq = 9.52% < 10%`) and L2 (`n=8`: `0.9601 -> 0.9871 -> 0.9904`, `8/8` wins, `33/33 well`), with side-by-side paired per-seed slopegraphs.
  - **Beat 5a `[01:31.42 – 01:47.60]`**:
    > "On the exact same six untouched L3 local holdout seeds, version-three scores point-nine-six-four-six, version-four pure physics reaches point-nine-eight-zero-nine, and offline ML adds point-zero-zero-three-three to reach point-nine-eight-four-two, winning five of six."
- **Stage 5b `[01:48.45 – 01:58.93]` (`~10.5 s` full-width parameter profile)**: All 52 L3 parameters ordered along `z_mm` comparing `v3_sealed` vs `v4_ml` on the same 6 holdout seeds (`52/52 well`, `49/52 < 0.05 σ_prior`, hardest `c1_lens.z_mm` reduced `2.49x` from `0.164` to `0.066 σ_prior`).
  - **Beat 5b `[01:48.45 – 01:58.58]`**:
    > "All fifty-two L3 parameters are well identified, with forty-nine under point-zero-five prior sigma and C1 axial error cut two-and-a-half-fold to point-zero-six-six."

## Act 6 `[01:58.93 – 02:16.08]` — Clean-Room Live HTTP Verification & Scientific Takeaway

- **Visuals**: Fig. 6a: Detached zero-`sklearn` clean-room live HTTP verification table explicitly distinguishing backend coverage (`L1` cross-checked identically on both `mlm3` and `TEM-twin` at `0.9888`; `L2 = 0.9950` and `L3 = 0.9840` verified on `TEM-twin`), with budget (`9.52% < 10%`) and wall-time (`923 s / 5,400 s`) headroom bars. Fig. 6b: Concise four-point scientific summary (`2θ_B ≈ λ/d_200`, `DIRECT_8192` + `eps_t = 1e-6`, 64-pt exact `A+B` defect correction, zero-leakage offline `±2σ` Winkler ML).
- **Beat 6a `[01:59.23 – 02:14.68]`**:
  > "Finally, our zero-scikit-learn bundle passes live HTTP verification: Level one cross-checked identically on mlm3 and TEM-twin at point-nine-eight-nine, and Levels two and three on TEM-twin at point-nine-nine-five and point-nine-eight-four. Thank you."
