# Using uncertainty to improve microscope calibration

**Titan 300 column reverse engineering · Challenge 2.4 · Solo pre-event practice**

[Two-minute demonstration](../outputs/validation/Titan.mp4) · [Interactive results](../outputs/validation/index.html) · [Paired data](../outputs/validation/scores.csv) · [Reproduction guide](11_titan_validation.md)

## Research question

Can the uncertainty reported by a calibration model reveal which microscope settings should change? In a public Titan 300 digital twin, I found that a model could fit beam positions while badly underestimating errors in two mini-condenser parameters. I changed the experiment and tested the correction on five previously unused simulated columns.

## Method

I removed the calibration specimen through the public interface, varied individual lenses and deflectors, and measured beam centroids. An independent model built from the nominal column predicted the observed positions. I fitted parameters in units of prior uncertainty using bounded least squares and a robust loss. Local sensitivity estimates provided uncertainty and identifiability diagnostics. I saved the predictions before requesting practice labels.

The original 75-frame Level 2 plan left two upstream lenses at nominal settings. The revised plan switched both off during 19 mini-condenser and objective measurements and lowered the gun deflector drive in three of those measurements. I froze the solver before collecting paired observations on the new columns.

## Results

| Level 2 metric across five new columns | Original | Revised |
|---|---:|---:|
| Acquisitions per column | 75 | 75 |
| Mean practice score | 0.8126 | 0.8488 |
| Lowest practice score | 0.7714 | 0.8159 |
| Parameters inside reported ±2σ intervals | 130/165 | 151/165 |
| Mean absolute error in mini-condenser gain, in reported σ | 10.08 | 0.65 |

The score improved on every column. The mean paired increase was 0.0362, with individual increases from 0.0234 to 0.0584. The practice evaluator weights point accuracy at 60% and interval quality at 40%.

Two additional tests examined the value of more observations. At Level 1, a greedy D-optimal sequence averaged 0.9688 after 16 frames and 0.9825 after 59. All ten new columns improved. The first 16 frames beat a fresh random selection on six of ten columns, with a paired bootstrap interval for the mean difference spanning zero. At Level 3, refitting three recorded columns gave mean scores of 0.7398 with centroids alone, 0.7103 with descending paths alone, and 0.7878 with the full 96-frame design.

## Interpretation and limitations

The most reproducible improvement came from changing the measurements after identifying a systematic calibration error. The Level 2 test estimates the joint effect of two interventions. The Level 3 comparisons also change the number of observations. Parameters within a column are correlated, and the number of independent columns is small. Physical validation remains open.

**Provenance.** Local simulations used [MLM3_Challenges](https://github.com/christophys/MLM3_Challenges/tree/7043f1dde98d5efa0c4d75bc4a541c51acc56750) and [EDMORE](https://github.com/ben-mengz/EDMORE/tree/82263a15a1d7be477c970e7fa24680b154ec2aea). AI tools assisted implementation, data analysis and drafting. The rehearsal uses synthetic narration. This document describes pre-event work.
