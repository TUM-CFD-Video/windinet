# 09 · SRBA: training on 8 orientations, with the shock direction as input

SRBA (101-frame version), 60 test simulations · 24 to 26 Nov 2026

## Question

Can we get a good [1, 1, 10] model without giving it the frame index (report 08)? We train it on all
8 orientations and tell it which way the shock travels.

## Setup

- **VAE:** the 8-orientation SRBA VAE (report 07).
- **DiT:** each training pair is shown in a random orientation.
  - The shock's travel direction (dx, dy) is given as two extra inputs, next to the Mach number and bubble
    count. In the stored data it is (1, 0).
  - Pairs starting at frames 1 to 8 are left out, because those frames are identical gas at rest.
- **Fix (second run):** continue the first run for 400 steps.
  - 30% of the training pairs start at frame 0, instead of 8%.
  - The input embedding gets a 10× learning rate.
- **Score:** one rollout per simulation, plus the mean of 8.

## Results

| Model | One rollout | Mean of 8 | Rollouts above 0.5 (of 480) |
|-------------------------------------------|-----------|---------|---------------------------|
| 8 orientations, 1200 steps | 0.243 | 0.171 | 10 |
| **+ fix, 400 more steps** | **0.137** | **0.108** | **0** |
| *given the frame index instead (report 08)* | *0.157* | – | – |

By Mach number, one rollout: 0.117 (Mach 1.3), 0.141 (1.7), 0.153 (2.1).

## What we learned

- **The first run sometimes sent the shock the wrong way.**
  - In SRBA the bubbles always sit near the wall the shock comes from, so the model inferred the direction from
    the bubble layout and ignored the direction input.
  - Simulations with a single bubble failed most often.
- **More pairs from frame 0 and a faster-learning embedding fixed it.** No rollout fails in any orientation.
- **This model beats the one given the frame index, with no time input at all** (0.137 against 0.157).
- **The mean of 8 helps a lot again** (0.137 to 0.108), as on Euler.

## Code

- Training: `magi_finetuning/train/train_onestep.py --d4-shock --skip-starts 8 --start0-frac 0.3 --emb-lr-mult 10`.
- Mean of 8: `magi_finetuning/eval/onestep_eval.py --ensemble-d4`.
