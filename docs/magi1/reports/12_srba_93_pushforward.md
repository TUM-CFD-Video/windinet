# 12 · SRBA: 93-frame data and pushforward training

SRBA, 93-frame trimmed data · 3 to 4 Dec 2026

## Question

The model's main error is drift over the rollout (report 10). Does training it on its own predictions
(pushforward, Brandstetter et al. 2022) reduce that drift? This is also our first result on the new 93-frame
data.

## Setup

- **New data:** the trimmed 93-frame SRBA set. Frame 0 is now the last frame before the shock arrives, so the
  workaround of skipping the first frames is no longer needed.
- **Both runs:** warm start from the report-09 model with the D4 VAE, 300 steps at lr 1e-5, on 4 GPUs.
- **Control:** the same recipe as before, on the new data.
- **Pushforward:**
  - For half of the training pairs, the input frame is replaced by the model's own prediction, made 1 or 2
    steps earlier.
  - No gradient flows through that prediction.
  - Cost: 33 s per step, against 22 s without.
- **Score:** 60 test simulations, frames 10 to 90.

## Results

| Run | One rollout | Mach 1.3 / 1.7 / 2.1 | Mean of 8 |
|---------------|-----------|---------------------|---------|
| control | 0.145 | 0.138 / 0.146 / 0.152 | 0.111 |
| **pushforward** | **0.142** | 0.129 / 0.142 / 0.155 | **0.108** |
| VAE round trip | 0.046 | | |

## What we learned

- **Pushforward helps a little, and the gain is real.**
  - The mean of 8 is better on 49 of the 60 simulations.
  - The single-rollout gain is small: 0.003 ± 0.002.
- **The gain is largest at low Mach.** Mach 2.1 did not improve.
- **No rollout failed** in any of the 8 orientations.
- **This is our best SRBA model.** It is uploaded to Hugging Face with the VAE and a README:
  `PretrainedVideoModels/magi1-4.5b-onestep-srba` (private).
- **Next:**
  - a stronger pushforward (deeper unrolls, more pairs, longer training);
  - then conditioning on the step size Δt, so one model handles several strides. This is not the
    absolute-time conditioning ruled out in report 08.

## Where

- Evaluations: `magi1_outputs/srba/onestep_eval/magi1_onestep_srba93_s10_dirfix_{ctrl,pf}_full_best/`, with
  videos.
