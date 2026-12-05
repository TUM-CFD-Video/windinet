# 10 · SRBA: where is the fine detail lost?

SRBA, 101-frame data · 1 to 2 Dec 2026

## Question

Predictions look smoother than the truth. Is the detail lost in the VAE, in a single model step, in the sampler,
or over the rollout?

## Setup

- **Model:** the baseline from report 09.
- **Case:** one hard simulation (Mach 2.1, 5 bubbles), channel velocity y.
- **"Teacher forced":** a single model step from the true previous frame.
- **"Rollout":** model steps from frame 0, each starting from the model's own previous output.
- **Fine detail:** power at wavenumbers k ≥ 32, as a fraction of the truth's, averaged over frames 10 to 90.
- **Error:** relative RMSE at frame 90.

## Results

| Prediction | Fine detail kept | Error at frame 90 |
|--------------------------------|----------------|-----------------|
| VAE round trip | 0.82 | 0.08 |
| teacher forced, 64 sampler steps | 0.72 | 0.30 |
| teacher forced, 4 sampler steps | 0.53 | 0.24 |
| rollout, 4 sampler steps | 0.47 | 0.67 |
| mean of 8 rollouts | 0.28 | – |

On the full test set with 32 sampler steps instead of 4:

| Sampler steps | One rollout | Mean of 8 |
|-------------|-----------|---------|
| 4 | **0.137** | **0.108** |
| 32 | 0.159 | 0.115 |

## What we learned

- **Most of the error comes from drift over the rollout, not from a single step.** The error is 0.24 after one
  step and 0.67 after nine.
- **More sampler steps give sharper but less accurate fields.** Sharper fields put fine structure in slightly
  wrong places, which VRMSE penalizes. We keep 4 steps.
- **Autoguidance (steering with an earlier checkpoint) had no visible effect.**
- **Averaging 8 rollouts removes most of the remaining detail.** That is the price of its lower error.
- **Next steps:** train the model on its own rollouts (pushforward, report 12). PatchGAN and training a DiT
  from scratch on the SDS VAEs were skipped.

## Where

- Panels, spectra and videos: `magi1_outputs/srba/panel4/`.
