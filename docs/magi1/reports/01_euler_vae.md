# 01 · Euler: adapting the MAGI-1 VAE to four physical fields

Euler, 500 test simulations · 21 to 25 Oct 2026

## Question

The MAGI-1 VAE was trained on RGB video. Can it learn to encode density, momentum x, momentum y and pressure
accurately enough to be the latent space of a flow model?

## Setup

- **Start:** the released MAGI-1 VAE. Its first and last layers are widened from 3 to 4 channels; the
  4th (pressure) starts at zero.
- **Training:** encoder and decoder fully finetuned for 20 epochs on 4 GPUs. Each step in the table below changes
  one thing compared with the step before.
- **Score:** VRMSE per field over all 100 predicted frames, test set.

## Results

| Step | What changed | Density | Mom. x | Mom. y | Pressure | Mean |
|----|------------------------------------------------------------|-------|------|------|--------|---------|
| 0 | released VAE, not finetuned (pressure read through the mean of the RGB filters) | 0.446 | 0.468 | 0.461 | 1.501 | 0.719 |
| 1 | finetuned with the LTX-Video recipe (pooled RMSE + gradient loss) | 0.358 | 0.102 | 0.108 | 1.104 | 0.418 |
| 2 | loss = VRMSE per field instead of pooled RMSE | 0.154 | 0.075 | 0.077 | 1.191 | 0.374 |
| 3 | + 20× learning rate on the new 4-channel layers | 0.815 | 0.075 | 0.077 | 0.388 | 0.339 |
| 4 | + wider decoder output and a small conv stack | 0.087 | 0.078 | 0.080 | 0.085 | 0.082 |
| 5 | + 40 epochs instead of 20 (**final Euler VAE**) | 0.084 | 0.074 | 0.076 | 0.081 | **0.079** |
| | *LTX-Video VAE (Weihao's thesis)* | | | | | *0.081* |

![Pressure before and after the decoder fix](figures/euler_vae_pressure.png)

*Pressure at frame 50 of a test simulation: true field, VAE reconstruction and error. Top: step 1. Bottom: final VAE.*


## What we learned

- **The decoder could not carry pressure.** MAGI-1's decoder rebuilds each pixel from only 4 output values.
  - Density and pressure competed for those values.
  - Changing the loss or learning rate gave either good pressure or good density, never both (steps 2 and 3).
- **The fix was architectural (step 4).** The decoder now produces 16 extra values per pixel, followed by a
  3-layer conv stack. Pressure error fell from 1.10 to 0.085, and the other fields stayed good.
- **Other changes did not help:**
  - initializing the pressure filter from the RGB filters;
  - log-transformed density and pressure;
  - dropping the score-distillation loss.
- **Remaining weakness: structure.** The final VAE matches the LTX-Video VAE on VRMSE but trails the WindiNet VAE
  on structure (1−SSIM 0.024 against 0.005 on frames 40 to 90). Its errors show the 8×8 patch grid.

## Code

Training: `magi_finetuning/train/train_vae.py`; architecture: `magi_finetuning/vae.py`. Final settings:

```
--recon-loss vrmse_per_channel --io-lr-mult 20 --decoder-extra-channels 16 --decoder-refine-channels 64 --epochs 40
```
