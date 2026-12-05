# 01 · Euler: a MAGI-1 VAE for four physical fields

Euler 256×256 · 21 to 25 Oct 2026

## Question

The MAGI-1 VAE was trained on RGB video. Can it be finetuned to encode density, momentum x, momentum y and
pressure well enough to serve as the latent space for a physics model?

## Setup

- **Start:** the released MAGI-1 VAE, with input and output widened from 3 to 4 channels.
- **Training:** full finetune of encoder and decoder, 20 epochs (40 for F3), 4 GPUs.
- **Each run changes one thing** compared with the run before it.
- **Score:** VRMSE per field over frames 1 to 100 on the 500 test simulations, then the mean over fields.

## Results

| VAE | What changed | Density | Mom. x | Mom. y | Pressure | Mean |
|-----------------------|---------------------------------------------|-------|------|------|--------|---------|
| released, not finetuned | pressure input = mean of the RGB filters | 0.446 | 0.468 | 0.461 | 1.501 | 0.719 |
| official | Weihao's LTX recipe: pooled RMSE + H1 + SDS | 0.358 | 0.102 | 0.108 | 1.104 | 0.418 |
| B | loss = VRMSE per field | 0.154 | 0.075 | 0.077 | 1.191 | 0.374 |
| AB | B + 20× learning rate on the 4-channel layers | 0.815 | 0.075 | 0.077 | 0.388 | 0.339 |
| E | AB + wider decoder output + small conv stack | 0.087 | 0.078 | 0.080 | 0.085 | 0.082 |
| **F3** | **E trained for 40 epochs** | 0.084 | 0.074 | 0.076 | 0.081 | **0.079** |
| *LTX VAE (Weihao)* | | | | | | *0.081* |

## What we learned

- **The decoder could not represent pressure.** It rebuilds each pixel from only 4 numbers, so density and
  pressure competed for them. The recipe change alone gave either pressure or density, never both (B, AB).
- **The fix was architectural.** Run E lets the decoder produce 16 extra values per pixel and adds a small
  conv stack. Pressure error fell from 1.10 to 0.085.
- **Other changes did not help:**
  - initializing the pressure filter differently;
  - log variables;
  - dropping SDS.
- **F3 is the VAE used for all Euler DiT runs.** It matches the LTX VAE.
- **Remaining gap:** F3 still trails the WindiNet VAE on structure (1−SSIM 0.024 against 0.005 on frames
  40 to 90). An 8×8 patch grid is visible in its errors.

## Where

- Run notes: `magi1_outputs/vae_experiments/EXPERIMENTS.md`.
- Checkpoint: `magi1_vae_F3_vrmse_loss_io_lr20_wide16_refine64_40epochs`.
