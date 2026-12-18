# Titan 300 · Challenge 2.4 — post-submission erratum

**19 December 2026 (UTC+8)** · [Original submission, ca91fc0](https://github.com/lilinmadoka/titan300-column-reverse-engineering/tree/ca91fc066528b55a2cad1e3bf7270dde7833d004)

This note corrects the README, technical documents and demo. The submitted solver, weights, experimental records and video remain unchanged. Rescoring all 42 saved predictions (three methods on 14 practice columns) with the official scoring code reproduced the per-case scores to the published precision. The final local means remain **0.9904 on L2** and **0.9842 on L3**. The organizers evaluate secret seeds separately.

## Identifiability and accuracy

The original README overstated the number of L3 parameters labeled `well` by the physics-only model. The [six recorded counts](research/outputs/v4_holdout_validation.json) are 49, 48, 47, 47, 47 and 47, giving **47.5/52** on average. The final model labeled 52/52 in each case. The [classification rule](client.py#L37) compares the reported standard deviation with one tenth of the prior standard deviation. “Zero ID mismatches” measures [internal consistency](research/tools/verify_standalone_bundle.py#L121). The jury assesses agreement with its own reference.

| L3 practice cases | Mean total | Point accuracy | Interval score | Coverage within ±2σ |
|---|---:|---:|---:|---:|
| v4 physics only | 0.98085 | 0.98753 | 0.97083 | 311/312 |
| v4 with learning | 0.98417 | 0.98731 | 0.97947 | 283/312 |

The score gain came from the interval component. Mean point accuracy fell slightly. On seed 938, only 37/52 intervals covered the true values. Parameters within one column share the same measurements, so these six columns provide limited evidence about calibration on new columns. The v3-to-v4 comparison also changed the acquisition schedule and budget.

## Corrections to the demonstration and methods

- **Signal-to-noise ratio, Fig. 2b.** We withdraw the claim that the ratio exceeded 5,000 to 1 wherever it appears. The [extraction script](research/tools/extract_video_data.py#L86) substituted 5000 when the observation lacked an SNR field. The [renderer](research/tools/render_demo_video.py#L387) displayed a fixed label. The pipeline did not establish that lower bound.
- **Geometry and inputs, Figs. 1a and 2b.** The nominal specimen and camera positions are **900 mm and 1610 mm**, respectively. The schematic incorrectly showed 899 mm and 1600 mm. The solver reads the [camera](physics.py#L1036) and [specimen](physics.py#L1085) positions from the model. L3 uses camera images and 70 settings for [public beam-current measurements](physics.py#L740).
- **Variance, Fig. 2a.** The 11.8-fold ratio compares the largest axial covariance eigenvalues under two local design calculations at the nominal model. The full design changes centroid sampling and includes diffraction, spot radii and current readings. This ratio cannot be interpreted as an 11.8-fold gain in position accuracy or attributed to diffraction alone.
- **Numerical stability, Fig. 3b.** The video used an 81-point sweep of gun-deflector rotation over ±0.004 prior standard deviations. The exported [extraction script](research/tools/extract_video_data.py#L301) instead sweeps C1 position. Repeating the rotation sweep reproduced the illustrated reduction in peak absolute horizontal slope from 3,258 to 14.1 µm per prior standard deviation. This example does not establish complete bias removal, smoothness at every setting or elimination of all incorrect solutions.

## Reproduction and scope

The 23 research tests passed in the development layout. A direct run of the submitted test suite in the exported layout yielded 12 passes, 3 skips, 7 errors and 1 failure. Some paths and fixtures depend on the development workspace. The root solver runs independently of those fixtures.

The [holdout protocol](research/outputs/protocol_v4.json) records the selected seeds and an exclusion count, but omits the full historical exclusion list. No overlap was found among the identifiers checked. The archive alone cannot verify every prior run or establish one-time use. Static checks cover selected code paths. Claims of complete isolation should be read within these limits.

AI tools assisted with implementation, testing, analysis, documentation and this post-submission review. The results concern simulations. Transfer to a physical microscope remains untested.
