# 06 · SRBA: does the Euler model work without SRBA training?

SRBA (101-frame version), 60 test simulations · Nov 2026

## Question

SRBA is also compressible gas dynamics. Can the best Euler video model (report 03) predict it with no SRBA
training, once SRBA is converted to Euler's variables and units?

## Setup

- **Model:** the Euler video model trained on 8 orientations, with the final Euler VAE.
  - 4 sampler steps.
  - γ = 1.4, since the gas is air.
- **Data conversion:**
  - SRBA's velocities become momenta.
  - All fields are scaled with a reference density of 1.204 kg/m³ and a reference velocity of 811 m/s.
- **Baseline ("copy"):** repeat the given frame for all later frames, the simplest possible prediction.

## Results

| Prediction | VRMSE |
|-----------------------------------|-----|
| Euler VAE round trip of SRBA frames | 0.287 |
| model, given frame 0 | 1.387 |
| copy frame 0 | 1.216 |
| model, given frame 10 | 0.780 |
| copy frame 10 | 1.283 |
| model, given frame 20 | 0.770 |

For comparison, the same VAE's round trip on Euler is 0.078.

## What we learned

- **There is no useful transfer.**
  - From frame 0 the model is worse than copying the frame. In SRBA, frame 0 is gas at rest before the shock
    arrives, so the next frames cannot be guessed from it.
  - From frame 10 on it beats copying, but 0.78 is far from usable.
- **The Euler VAE does not fit SRBA.** Its round trip is 0.287, against 0.078 on Euler.
- **SRBA needs its own VAE and DiT** (reports 07 and 08). From here on, every SRBA model starts from the
  released MAGI-1 weights rather than from our Euler models, as agreed with Harish.

## Code

- `magi_finetuning/eval/srba_zero_shot.py`.
- Unit conversion check: `magi_finetuning/eval/srba_transfer_check.py`.
