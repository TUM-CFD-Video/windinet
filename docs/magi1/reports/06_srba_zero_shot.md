# 06 · SRBA: does the Euler model transfer without training?

2D shock–bubble (SRBA), 101-frame data · Nov 2026

## Question

SRBA is also compressible gas dynamics. Can our best Euler video model predict it with no SRBA training, once
SRBA is converted into Euler's units?

## Setup

- **Model:** the D4-trained Euler video model and the F3 VAE (reports 01 and 03), 4 sampler steps, γ = 1.4 (air).
- **Data mapping:** SRBA fields converted to Euler's density, momentum and pressure, with
  ρ_ref = 1.204 kg/m³ and u_ref = 811 m/s.
- **Score:** 60 SRBA test simulations. "Copy" means repeating the given frame, the simplest possible baseline.

## Results

| Prediction | VRMSE |
|--------------------------------|-----|
| F3 VAE round trip of SRBA frames | 0.287 |
| model from frame 0 | 1.387 |
| copy frame 0 | 1.216 |
| model from frame 10 | 0.780 |
| copy frame 10 | 1.283 |
| model from frame 20 | 0.770 |

For comparison, the F3 VAE round trip on Euler is 0.078.

## What we learned

- **No useful zero-shot transfer.**
  - From frame 0 the model is worse than copying the frame. Frame 0 is the gas at rest before the shock
    arrives, so the model cannot know what comes next.
  - From frame 10 onwards it beats copying, but 0.78 is far from usable.
- **The Euler VAE does not fit SRBA.** Its round trip is 0.287, against 0.078 on Euler.
- **Conclusion:** SRBA needs its own VAE (report 07) and its own DiT training (report 08). From here on we
  start from the released MAGI-1 weights, as Harish asked, not from our Euler checkpoints.

## Where

- Results: `magi1_outputs/srba/zero_shot_d4aug_4steps/summary.md`.
- Unit mapping check: `magi1_outputs/srba/transfer_check/`.
