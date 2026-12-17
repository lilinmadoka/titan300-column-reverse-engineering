# Which measurements separate coupled microscope parameters?

**Titan 300 projection-column calibration · Challenge 2.4 L1 · Pre-event practice**

Several combinations of lens and deflector settings can move the beam in similar ways. We asked whether changing the reference used for eight measurements would help distinguish those combinations at a fixed acquisition budget.

## Experiment

We used the [public digital twin](https://github.com/christophys/MLM3_Challenges/tree/7043f1dde98d5efa0c4d75bc4a541c51acc56750/titan_column_L1) to collect specimen-out images. Each frame supplies two observations, the horizontal and vertical centroids of the beam. The default acquisition sequence combines zero-field references, single-lens sweeps and paired excitations. It uses the two image deflectors and two known upstream beam deflectors.

We fit 18 hidden parameters with an independent central-ray model built from the public design. The estimator scales parameters by their prior uncertainties, applies bounded least squares and switches to a robust loss when a residual exceeds four assigned standard errors. A local Jacobian provides an identifiability estimate. We multiply local standard deviations by 1.6 as an empirical allowance for model error. We write estimates before requesting practice labels.

## Results on six held-out practice seeds

| Design | Frames used | Mean score | Lowest score |
|---|---:|---:|---:|
| Nominal values and prior uncertainty | 0 | 0.4252 | 0.3854 |
| Lower beam deflector as reference | 51 | 0.9079 | 0.8269 |
| Replace eight lower-reference frames with upper-reference frames | 51 | 0.9829 | 0.9724 |
| Keep both sets of frames | 59 | 0.9840 | 0.9759 |

The replacement improved the score on all six seeds. Both 51-frame analyses used subsets of the same acquisitions with matched lens settings. The replacement changed both the deflector and its drive amplitude. A separate 51-frame acquisition on practice seed 902 scored 0.9792.

The full design reached mean accuracy 0.9886 and mean interval score 0.9771. All 108 parameter values fell inside the reported ±2σ intervals. Six columns give limited evidence about calibration because parameters within each column are correlated. The weighted residual RMS of 10.87 on seed 753 warrants further investigation even though its score exceeded 0.975. Future tests should predict centroids under unseen commands, compare alternative drive amplitudes, and examine interval coverage on fresh columns.

These results apply to local L1 practice simulations. They establish neither a leaderboard position nor performance on a physical microscope. The [source and reproduction guide](08_solo_practice.md) identify pre-event work. Any event submission should document its additional contributions separately.

## Two-minute recording outline

| Time | Show | Narration cue |
|---|---|---|
| 0–15 s | Beam centroid map | Can we infer 18 hidden properties when different components can move the beam in similar ways? |
| 15–35 s | Switch seed and zoom to the reference points | Start with a public model, remove the specimen, change the lens settings and measure the beam centre. |
| 35–60 s | Two 51-frame bars | The lens schedule stays fixed. Eight frames use a different upstream reference and drive. The mean score rises from 0.908 to 0.983. |
| 60–80 s | Full 59-frame result and seed table | The full design reaches 0.984. Every held-out practice seed benefits from the swap. |
| 80–105 s | Expand the 18 estimates on seed 753 | We check uncertainty separately. The intervals cover the targets, but large image residuals still warrant investigation. |
| 105–120 s | Run command and source link | The next test is whether the model predicts the beam under new commands. All figures here are from practice runs. |
