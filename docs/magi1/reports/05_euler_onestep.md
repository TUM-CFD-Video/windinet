# 05 · Euler: one-step model [1, 1, 10]

Euler 256×256 · 21 to 23 Nov 2026

## Question

Can the same one-step setup that works on SRBA replace the video model on Euler: one frame in, the frame 10
later out, rolled out autoregressively?

## Setup

- **VAE:** the released MAGI-1 VAE finetuned on single Euler frames with the F3 design (validation VRMSE 0.053).
- **DiT:** full finetune from the released MAGI-1 weights, conditioned on γ, 1200 steps at lr 1e-5.
  - Every pair is shown in a random one of the 8 orientations.
- **Rollout:** 9 steps (frames 10, 20, …, 90) with 4 sampler steps each.
- **Score:** 500 test simulations, the same frames and metric as the video model.

## Results

| Model | VRMSE | MLW |
|-----------------------------------|-----|----|
| one-step [1, 1, 10] | 0.402 | 70.9 |
| video model, one sample (report 03) | 0.240 | 63.9 |
| video model, mean of 8 symmetries | 0.199 | 54.9 |
| single-frame VAE round trip | 0.063 | 50.7 |

VRMSE by γ (one-step model): from 0.38 to 0.44 across the six γ values (worst at γ 1.13).

## What we learned

- **On Euler the one-step model is much worse than the video model** (0.40 against 0.24).
  - The video model has seen 24 consecutive frames in each chunk.
  - The one-step model sees one frame and must jump 10 frames ahead.
- **The VAE is not the cause.** Its round trip is 0.063.
- **We kept the video model as the Euler result.** The one-step work continued on SRBA, where it does well
  (reports 08 to 12).

## Where

- Evaluation: `magi1_outputs/euler/onestep_eval/magi1_onestep_euler_s10_full_d4_full_best/summary.md`.
- Checkpoint: `magi1_onestep_euler_s10_full_d4`.
