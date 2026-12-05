# 08 · SRBA: first one-step models

SRBA (101-frame version), 60 test simulations · 20 to 24 Nov 2026

## Question

Which one-step setup works on SRBA? We compare LoRA with full finetuning, and stride 10 with stride 1.

## Setup

- **Model:** the released 4.5B DiT with the single-frame SRBA VAE (report 07), conditioned on the Mach number and
  the number of bubbles.
  - The DiT sees two chunks: the clean frame t, and the frame t + stride to generate.
- **Training data:** pairs of frames from the 240 training simulations, with random up/down mirroring.
- **Score:** VRMSE on frames 10, 20, …, 90, rolled out from frame 0, one rollout per simulation, 4 sampler steps.

## Results

| Model | VRMSE |
|------------------------------------------------------------|----------------------|
| [1, 1, 10], LoRA rank 32, 3000 steps | 0.377 |
| [1, 1, 10], full finetune, 1200-step schedule (best at step 600) | 0.359 |
| [1, 1, 10], full finetune, 600-step schedule | 0.442 |
| [1, 1, 10], full finetune, also given the frame index | 0.157 |
| [1, 1, 1], full finetune, also given the frame index, 600 steps | 0.566 (validation set) |

## What we learned

- **Full finetuning beats LoRA,** and LoRA was dropped.
- **The first frames confuse the model.**
  - In this version of the data the first 5 to 8 frames are identical (gas at rest), so from a single frame
    the model cannot tell how far the simulation has progressed.
  - It ran about 2 frames ahead of the truth. Scored against frame t + 2 instead of t, its error drops from
    0.359 to 0.306.
- **Giving it the frame index fixed this (0.157), but it was ruled out.** A surrogate should not need the
  absolute time. Report 09 solves the problem without it, and the 93-frame data (report 12) removes the cause.
- **Stride 1 is much worse than stride 10.** It needs 90 steps instead of 9 to reach frame 90, so errors pile up
  10 times as often.

## Code

`magi_finetuning/train/train_onestep.py`:

- `--stride 10` or `--stride 1`;
- `--mirror-y`;
- `--lora-rank 32` for LoRA;
- `--time-scalar` for the frame index.
