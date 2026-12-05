# 02 · Euler: finetuning the MAGI-1 video model

Euler, 500 test simulations · 22 Oct to 13 Nov 2026

## Question

How close does MAGI-1, finetuned as a video model, get to WindiNet's Wan model when it generates a whole
simulation from its first frame?

## Setup

- **Task:**
  - Frame 0 is given, as in image-to-video.
  - The model generates frames 1 to 100 in chunks of 24 frames, each chunk conditioned on the earlier ones,
    and on γ.
- **Model:** the released 4.5B DiT on the final Euler VAE (report 01).
  - Full finetune, 8-bit AdamW, 4 GPUs.
  - The first 8000 steps took about 160 GPU-hours.
- **Score:** VRMSE on frames 10, 20, …, 90; one sample per simulation, 64 sampler steps.

## Results

| Model | VRMSE |
|------------------------------------------------------------|---------|
| LoRA rank 32, 1500 steps, on an early VAE without working pressure (all 100 frames) | 1.03 |
| Full finetune, 8000 steps at lr 1e-5 | 0.286 |
| + 6000 steps at lr 2e-6 | 0.267 |
| **+ 10,000 steps at lr 5e-6** | **0.246** |
| *WindiNet Wan model (stride 2, stage 3)* | *0.234* |
| *VAE round trip (best possible for our model)* | *0.078* |

- **Sampler:** denoising 4 chunks at once, as MAGI-1 does at release, was slightly better than one chunk at a
  time and twice as fast.
- **Other metrics of the best model:** RMSE 0.030, 1−SSIM 0.029, MLW 63.5. The Wan model: 0.028, 0.025, 51.2.

## What we learned

- **Full finetuning works; LoRA did not.**
- **More training kept helping.** Each continuation improved about 470 of the 500 simulations and every γ.
  - Each restart first made the model worse; the gain came only once the learning rate had decayed below
    about 6e-7.
  - The higher learning rate (5e-6) gave no more gain per GPU-hour than 2e-6.
- **The model started to memorize its training simulations.** It improved 25% on them, against 11 to 14% on
  simulations it never saw. Training on the 8 orientations fixed this (report 03).
- **MLW barely moved** (65.2 to 63.5). The VAE alone already scores 53.

## Code

- Training: `magi_finetuning/train/train_full.py` (calls `finetune.py`).
- Evaluation: `magi_finetuning/eval/evaluate.py`.
