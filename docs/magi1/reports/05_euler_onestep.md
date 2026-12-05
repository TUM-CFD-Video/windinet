# 05 · Euler: one-step model [1, 1, 10]

Euler, 500 test simulations · 21 to 23 Nov 2026

## Question

Can a one-step model (one frame in, the frame 10 later out, repeated 9 times) replace the video model on Euler?
This setup works well on SRBA (reports 08 to 12).

## Setup

- **VAE:** the released MAGI-1 VAE finetuned on single Euler frames, with the same design as the final Euler VAE
  (report 01). Validation VRMSE 0.053.
- **DiT:** full finetune from the released weights, conditioned on γ, 1200 steps at lr 1e-5.
  - Each training pair is shown in a random one of the 8 orientations.
  - The DiT sees two chunks: clean frame t, and frame t + 10 to generate.
- **Rollout:** 9 steps to reach frames 10, 20, …, 90, with 4 sampler steps each.
- **Score:** the same frames, metric and test set as the video model.

## Results

| Model | VRMSE | MLW |
|-----------------------------------|-----|----|
| one-step [1, 1, 10] | 0.402 | 70.9 |
| video model, one sample (report 03) | 0.240 | 63.9 |
| video model, mean of 8 (report 03) | 0.199 | 54.9 |
| single-frame VAE round trip | 0.063 | 50.7 |

The one-step model's VRMSE ranges from 0.37 to 0.44 across the 10 values of γ.

## What we learned

- **On Euler the one-step model is much worse than the video model** (0.40 against 0.24).
  - The video model sees and generates 24 consecutive frames at a time.
  - The one-step model sees a single frame and must jump 10 frames ahead.
- **The VAE is not the cause.** Its round trip is 0.063.
- **The video model remains the Euler result.** The one-step work continued on SRBA, where it does well.

## Code

- Training: `magi_finetuning/train/train_onestep.py --stride 10 --d4` with `MAGI_DATASET=euler`.
- Evaluation: `magi_finetuning/eval/onestep_eval.py`.
- Single-frame VAE: `train_vae.py --frames-per-sim 8`.
