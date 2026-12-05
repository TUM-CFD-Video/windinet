# SDS anchoring (DPA) for the SRBA VAE

Ishwar, 5 Dec 2026

## Question

Does anchoring the VAE to a diffusion prior (diffusion-prior-anchoring) give a latent space that the one-step DiT
models better?

## Setup

All three runs finetune the same VAE with the same recipe. The only differences are the SDS settings in the table
below.

- **Start:** our D4 VAE (validation VRMSE 0.041).
- **Data:** the trimmed 93-frame SRBA dataset.
- **Training:** 1000 steps, learning rate 1e-5, warmup 50, per-channel VRMSE reconstruction loss.
- **Anchor:** our best one-step DiT [1, 1, 10], frozen, scoring frame t + 10 given frame t.
  - The paper anchors to the released pretrained model instead; we have not tried that yet.

| Run | SDS weight | Noise levels | Decoder noise floor |
|---|---|---|---|
| w0 (control) | 0 | – | off |
| dpa | 0.005 | half from the DiT's schedule, half uniform in log-SNR over [−8, 4] | σ0 = 0.135 |
| dpa_x10 | 0.05 | as dpa | σ0 = 0.135 |

Our loss is twice the paper's, so a weight of 0.005 equals the paper's β = 0.01 for the wind setting.

## Results

After training each VAE, we warm-started the best DiT on it for 100 steps and evaluated on the 60 test simulations
(VRMSE, frames 10 to 90).

| VAE | Single rollout | 8-way ensemble | Latent grid pattern (1 = none) |
|---|---|---|---|
| D4 VAE, unchanged | 0.137 | 0.108 | 1.38 |
| w0 (control) | 0.139 | 0.109 | 1.37 |
| dpa | 0.168 | 0.128 | 1.09 |
| dpa_x10 | 0.152 | 0.126 | 1.08 |

## Conclusion

- DPA removes the 8-pixel grid pattern that the VAE leaves in the predictions.
- DPA does not improve VRMSE yet: both DPA runs are worse than the control.
- This comparison favours the control, though. The DiT was trained on the old latents, and 100 steps is not
  enough to adapt fully to a changed latent space.
- A fair test would train a DiT from the released MAGI-1 weights on each VAE. Following the paper more closely,
  the anchor would be the released model rather than our finetuned DiT.

## How to reproduce

The code is on branch `dev-ishwar`, commit `c26a1b0`.

```
sbatch jobs/jupiter/magi1/srba_vae_sds.sbatch 0     w0
sbatch jobs/jupiter/magi1/srba_vae_sds.sbatch 0.005 dpa     --sds-mix 0.5 --sds-noise-floor
sbatch jobs/jupiter/magi1/srba_vae_sds.sbatch 0.05  dpa_x10 --sds-mix 0.5 --sds-noise-floor
```

- The SDS options are in `magi_finetuning/train/train_vae.py`.
- The full arguments of each run are saved in its `args.yaml`.
