# MAGI-1 for fluid simulation: overview of experiments

Ishwar · Oct to Dec 2026 · one page per experiment (reports 01 to 12)

All models are finetuned from the released MAGI-1 4.5B video model and its VAE. Errors are VRMSE on frames
10, 20, …, 90 of the test set, rolled out from frame 0 (lower is better). "Mean of 8" is the average of
8 rollouts started from the 8 flipped or swapped versions of frame 0.

## Euler 256×256 (500 test simulations)

| # | Experiment | Main result |
|----|------------------------------|------------------------------------------------------------|
| 01 | VAE for 4 physical fields | Fixing the decoder made pressure work: VAE error 0.72 → 0.079, on par with the LTX VAE |
| 02 | Video DiT, full finetune | 0.286 after 8000 steps, 0.246 after two continuations; Wan 0.234 |
| 03 | Symmetry ensemble, D4 training | Mean of 8: **0.199**, better than Wan; D4 training removes memorization |
| 04 | Ideas that did not help | Training tweaks and physics constraints: no gain |
| 05 | One-step model [1, 1, 10] | 0.402, much worse than the video model |

## SRBA 256×256 (60 test simulations)

| # | Experiment | Main result |
|----|---------------------------------|------------------------------------------------------------|
| 06 | Euler model without SRBA training | No transfer: worse than copying frame 0 |
| 07 | Single-frame VAE | Validation 0.041 with D4 training |
| 08 | First one-step models | LoRA dropped; [1, 1, 10] beats [1, 1, 1]; frame index helps but is ruled out |
| 09 | 8 orientations + shock direction | **0.137** one rollout, **0.108** mean of 8, no failures, no time input |
| 10 | Where fine detail is lost | Mainly drift over the rollout; 4 sampler steps beat 32 |
| 11 | SDS anchoring of the VAE (DPA) | Removes the grid pattern, no VRMSE gain yet |
| 12 | 93-frame data + pushforward | **0.142** one rollout, **0.108** mean of 8; best model, on Hugging Face |

## Best models

| Dataset | Model | One sample | Mean of 8 |
|----------------|------------------------------------------------|----------|---------|
| Euler | video DiT, 24,000 steps (report 02) | 0.240 | 0.199 |
| SRBA (93 frames) | one-step [1, 1, 10] with pushforward (report 12) | 0.142 | 0.108 |

## Next

- Stronger pushforward training on SRBA.
- Conditioning on the step size Δt, so one model handles several strides. This is not the absolute-time
  conditioning that was ruled out.
- A fair test of the DPA VAE: a DiT trained from the released weights on it.
