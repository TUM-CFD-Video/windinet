# 09 · SRBA: 8 orientations and shock-direction conditioning

SRBA, 101-frame data · 24 to 26 Nov 2026

## Question

Can we get a good [1, 1, 10] model without frame-index conditioning by training on all 8 orientations, and
telling the model which way the shock travels?

## Setup

- **VAE:** the D4 SRBA VAE (report 07).
- **DiT:** each training pair is shown in a random one of the 8 orientations.
  - The shock's direction (dx, dy) is given as two extra conditioning numbers, next to Mach and bubbles.
  - Rollouts that start at frames 1 to 8 are skipped (identical frames at rest).
- **Fix run:** warm start from the first run for 400 steps.
  - 30% of the pairs start at frame 0 (was 8%).
  - The conditioning embedding gets a 10× learning rate.
- **Score:** 60 test simulations, one rollout, plus the mean of the 8 rollouts from the 8 orientations of frame 0.

## Results

| Run | One rollout | Mean of 8 | Rollouts above 0.5 (of 480) |
|------------------------------------------|-----------|---------|---------------------------|
| D4, 1200 steps | 0.243 | 0.171 | 10 |
| **D4 + direction fix, +400 steps** | **0.137** | **0.108** | **0** |
| *frame-index model (report 08, ruled out)* | *0.157* | – | – |

By Mach, one rollout: 0.117, 0.141 and 0.153 for Mach 1.3, 1.7 and 2.1.

## What we learned

- **The first run sometimes sent the shock the wrong way.** In SRBA the bubbles always sit near the inflow
  wall, so the model learned the direction from where the bubbles are and ignored the direction input.
  Simulations with a single bubble failed most often.
- **More frame-0 pairs and a faster embedding fixed it.** There are no failures in any orientation.
- **This model beats the frame-index model with no time input** (0.137 against 0.157). It became our SRBA
  baseline.
- **Averaging the 8 orientations helps a lot again** (0.137 to 0.108), as on Euler.

## Where

- Evaluation: `magi1_outputs/srba/onestep_eval/magi1_onestep_srba_s10_d4shock_vaed4_dirfix_full_best/`.
- Checkpoint: `magi1_onestep_srba_s10_d4shock_vaed4_dirfix`.
