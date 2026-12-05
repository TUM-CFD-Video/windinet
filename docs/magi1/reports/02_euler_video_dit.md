# 02 · Euler: finetuning the MAGI-1 video DiT

Euler 256×256 · 22 Oct to 13 Nov 2026

## Question

How close does the finetuned MAGI-1 4.5B video model get to the Wan baseline when it rolls out a whole
simulation from its first frame?

## Setup

- **Task:** frame 0 is given as an image; the model generates frames 1 to 100 in chunks, conditioned on γ.
- **Model:** the released MAGI-1 4.5B DiT on the F3 VAE (report 01), full finetune with 8-bit AdamW on 4 GPUs.
- **Score:** VRMSE on frames 10, 20, …, 90, 500 test simulations, one sample per simulation.

## Results

| Model | VRMSE |
|------------------------------------------------------------|-----------------|
| LoRA, rank 32, 1500 steps (on the first VAE, which had broken pressure) | 1.03 (all frames) |
| Full finetune, 8000 steps at lr 1e-5 | 0.286 |
| + 6000 steps at lr 2e-6 | 0.267 |
| **+ 10,000 steps at lr 5e-6** | **0.246** |
| *Wan 256, stride 2, stage 3 (Harish)* | *0.234* |
| *F3 VAE round trip (lower bound for our model)* | *0.078* |

- Sampling 4 chunks at once with MAGI-1's own sampler cut the all-frames error from 0.283 to 0.275 and halved
  the time.
- The best model's other metrics: RMSE 0.030, 1−SSIM 0.029, MLW 63.5. Wan's are 0.028, 0.025 and 51.2.

## What we learned

- **Full finetuning works; LoRA did not.**
- **More training kept helping.** Each continuation improved about 470 of the 500 simulations and every γ.
  - Each restart first made the model worse; the gain appeared only once the learning rate had decayed below
    about 6e-7.
  - The higher learning rate (5e-6) gave no more gain per core-hour than 2e-6.
- **The model began to memorize its training simulations.** It improved 25% on training simulations against
  11 to 14% on unseen ones. Training on the 8 orientations fixed this (report 03).
- **MLW hardly moved** (65.2 to 63.5). The VAE alone already scores 53 on it.

## Where

- Results per run: `magi1_outputs/dit_experiments/<run>/eval/results.md`.
- Summary: `magi1_outputs/progress.md`.
