# 08 · SRBA: first one-step models

SRBA, 101-frame data · 20 to 24 Nov 2026

## Question

Which one-step setup works on SRBA, written as [frames in, frames out, stride]? We compare LoRA with full
finetuning, and [1, 1, 10] with [1, 1, 1].

## Setup

- **Model:** the released MAGI-1 4.5B DiT on the single-frame VAE (report 07), conditioned on Mach number and
  number of bubbles.
- **Task:** the DiT sees the clean latent of frame t and generates frame t + stride. Rollouts start from frame 0.
- **Score:** VRMSE on frames 10, 20, …, 90, 60 test simulations, one rollout each, 4 sampler steps.

## Results

| Run | VRMSE |
|------------------------------------------------------------|------------------|
| [1, 1, 10] LoRA rank 32, 3000 steps | 0.377 |
| [1, 1, 10] full finetune, y-mirror augmentation, 1200 steps (best at 600) | 0.359 |
| [1, 1, 10] same, 600-step schedule | 0.442 |
| [1, 1, 10] full finetune + frame-index conditioning | 0.157 |
| [1, 1, 1] full finetune + frame-index conditioning, 600 steps | 0.566 (validation) |

## What we learned

- **LoRA was dropped** (Harish: "this lora is bad"). Every model since is a full finetune.
- **The first frames are a problem.**
  - In the old data the first 5 to 8 frames are identical gas at rest, so from frame 0 the model cannot tell
    how far along the simulation is.
  - It ran about 2 frames ahead of the truth: scored against frame t + 2 instead of t, its error drops from
    0.359 to 0.306.
- **Conditioning on the frame index fixed this (0.157), but Harish ruled it out.** A model should not know the
  absolute time. Report 09 solves the problem without it.
- **[1, 1, 1] is much worse than [1, 1, 10].** It takes 90 steps instead of 9 to reach frame 90, so errors pile
  up 10 times as often.

## Where

- Evaluations: `magi1_outputs/srba/onestep_eval/magi1_onestep_srba_s10_{lora,full_mirror,full_mirror_600,full_mirror_600_time}_*`.
