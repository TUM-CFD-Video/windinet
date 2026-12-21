# MAGI-1 as a flow surrogate: summary of results

Ishwar Govind · Oct to Dec 2026 · terms and setup: see the introduction

All numbers are VRMSE on frames 10, 20, …, 90 of the test set, rolled out from frame 0 (lower is better).
"Mean of 8" averages the rollouts from the 8 flipped and swapped versions of frame 0.

## Euler (500 test simulations)

| # | Experiment | Main result |
|----|------------------------------------------------|------------------------------------------------------------|
| 01 | Adapting the VAE to 4 physical fields | Pressure needed a wider decoder output; final VAE error 0.079, on par with the LTX-Video VAE |
| 02 | Finetuning the video model | 0.286 after 8000 steps, 0.246 after two more training runs; WindiNet's Wan model: 0.234 |
| 03 | Symmetry ensemble, 8-orientation training | Mean of 8: **0.199**, better than the Wan model |
| 04 | Ideas that did not help | Several training changes and physics constraints: no gain |
| 05 | One-step model [1, 1, 10] | 0.402, much worse than the video model |

## SRBA (60 test simulations)

| # | Experiment | Main result |
|----|------------------------------------------------|------------------------------------------------------------|
| 06 | Euler model applied to SRBA without training | No transfer: worse than repeating frame 0 |
| 07 | VAE for single SRBA frames | Round trip 0.047; 0.041 in validation |
| 08 | First one-step models | Full finetuning beats LoRA; [1, 1, 10] beats [1, 1, 1] |
| 09 | 8 orientations and shock-direction input | **0.137** one rollout, **0.108** mean of 8 |
| 10 | Where fine detail is lost | Mostly error growth over the rollout |
| 11 | Anchoring the VAE to the diffusion model (DPA) | Removes a grid artefact, but no gain in VRMSE yet |
| 12 | Trimmed 93-frame data, pushforward training | 0.142 one rollout, 0.108 mean of 8 (4.5B) |
| 13 | A 118M MAGI-1 trained from scratch | 0.115 one rollout, 0.092 mean of 8; beats the 4.5B, 14× faster |
| 14 | Sampler steps for the 118M model | More steps: sharper one rollout, higher error; keep 4 |
| 15 | Training the 118M model longer (30,000 steps) | **0.096** one rollout, **0.077** mean of 8; best SRBA model |
| 16 | Deeper pushforward on the 118M model | 1 to 2% lower error, at 2.7× the training time |
| 17 | Four input frames [4, 1, 10] | No gain at equal training |
| 18 | One model for strides 5, 10 and 20 (Δt as input) | Follows Δt exactly; 8% worse at stride 10; stride 20 only 1% worse |
| 19 | Local detail error (LDE) as a VAE decoder loss | More detail (LDE 6 to 22% lower), VRMSE 1 to 4% higher |

## Best models

| Dataset | Model | One sample | Mean of 8 |
|---------------|------------------------------------------------------------|----------|---------|
| Euler | video model, 24,000 training steps (reports 02 and 03) | 0.240 | 0.199 |
| SRBA, 93 frames | one-step [1, 1, 10], 118M from scratch, 30,000 steps (report 15) | 0.096 | 0.077 |

## Main lessons

- **Full finetuning of MAGI-1 works for both datasets; LoRA does not.** On SRBA a 118M MAGI-1 trained from
  scratch beats the finetuned 4.5B (report 13): video pretraining does not help there. Training it longer
  gave another 17% (report 15).
- **The VAE needs an architectural change for physical fields.** Its decoder had too few output values per pixel
  to carry pressure.
- **Averaging over the 8 orientations is the largest single gain** on both datasets, at the cost of some
  sharpness.
- **On Euler the video model is far better than a one-step model.** On SRBA the one-step model works well.
- **Most remaining error comes from errors piling up over the rollout,** not from a single prediction. More
  sampler steps do not fix it (reports 10 and 14). Four input frames did not help either (report 17).

## Next

- Pushforward at the end of a long training run, where plain training has levelled off (reports 15 and 16).
- A somewhat larger model trained from scratch, since training longer still helped.
- The VAE decoder with the LDE loss again, at a lower learning rate (report 19).
