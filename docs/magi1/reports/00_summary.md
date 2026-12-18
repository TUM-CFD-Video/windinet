# MAGI-1 as a flow surrogate: summary of results

Ishwar Govind · Oct to Dec 2026 · terms and setup: see the introduction

All numbers are VRMSE on frames 10, 20, …, 90 of the test set, rolled out from frame 0 (lower is better).
"Mean of 8" averages the rollouts from the 8 flipped and swapped versions of frame 0.

## Euler (500 test simulations)

| # | Experiment | Main result |
|----|------------------------------------------------|------------------------------------------------------------|
| 01 | Adapting the VAE to 4 physical fields | Pressure needed a wider decoder output; final VAE error 0.079, on par with the LTX-Video VAE |
| 02 | Finetuning the video model | 0.286 after 8000 steps, 0.246 after two more training runs; WindiNet's Wan model: 0.234 |
| 03 | Symmetry ensemble and training on 8 orientations | Mean of 8: **0.199**, better than the Wan model |
| 04 | Ideas that did not help | Several training changes and physics constraints: no gain |
| 05 | One-step model [1, 1, 10] | 0.402, much worse than the video model |

## SRBA (60 test simulations)

| # | Experiment | Main result |
|----|----------------------------------------------|------------------------------------------------------------|
| 06 | Euler model applied to SRBA without training | No transfer: worse than repeating frame 0 |
| 07 | VAE for single SRBA frames | Round trip 0.047, validation 0.041 after training on 8 orientations |
| 08 | First one-step models | Full finetuning beats LoRA; [1, 1, 10] beats [1, 1, 1] |
| 09 | 8 orientations and shock-direction input | **0.137** one rollout, **0.108** mean of 8 |
| 10 | Where fine detail is lost | Mostly error growth over the rollout |
| 11 | Anchoring the VAE to the diffusion model (DPA) | Removes a grid artefact, but no gain in VRMSE yet |
| 12 | Trimmed 93-frame data and pushforward training | 0.142 one rollout, 0.108 mean of 8 (4.5B) |
| 13 | A 118M MAGI-1 trained from scratch | **0.115** one rollout, **0.092** mean of 8; best SRBA model, 14× faster |

## Best models

| Dataset | Model | One sample | Mean of 8 |
|---------------|------------------------------------------------------|----------|---------|
| Euler | video model, 24,000 training steps (reports 02 and 03) | 0.240 | 0.199 |
| SRBA, 93 frames | one-step [1, 1, 10], 118M from scratch (report 13) | 0.115 | 0.092 |

## Main lessons

- **Full finetuning of MAGI-1 works for both datasets; LoRA does not.** On SRBA a 118M MAGI-1 trained from
  scratch beats the finetuned 4.5B (report 13): video pretraining does not help there.
- **The VAE needs an architectural change for physical fields.** Its decoder had too few output values per pixel
  to carry pressure.
- **Averaging over the 8 orientations is the largest single gain** on both datasets, at the cost of some
  sharpness.
- **On Euler the video model is far better than a one-step model.** On SRBA the one-step model works well.
- **Most remaining error comes from errors piling up over the rollout,** not from a single prediction.

## Next

- With the fast 118M model: longer training, deeper pushforward, more history frames per step.
- One model for several strides, by giving it the step size Δt as an input. This is different from giving it
  the absolute time, which was ruled out (report 08).
