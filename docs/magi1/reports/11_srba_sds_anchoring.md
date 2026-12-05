# 11 · SRBA: SDS anchoring of the VAE (DPA)

SRBA, 93-frame data for the VAE · 1 to 2 Dec 2026

## Question

Does anchoring the VAE to a diffusion prior (diffusion-prior-anchoring) give a latent space that the one-step
DiT models better?

## Setup

- **All three runs:** finetune the D4 VAE (report 07) with the same recipe, 1000 steps at lr 1e-5 on the
  93-frame data.
- **Anchor:** our best one-step DiT (report 09), frozen, scoring frame t + 10 given frame t. The paper anchors to
  the released pretrained model instead.
- **Test:** each new VAE was then paired with the best DiT, warm-started for 100 steps, and evaluated on 60 test
  simulations.

| Run | SDS weight | Noise levels | Decoder noise floor |
|------------|----------|------------------------------------------------------------|-------------------|
| w0 (control) | 0 | – | off |
| dpa | 0.005 | half from the DiT's schedule, half uniform in log-SNR over [−8, 4] | σ0 = 0.135 |
| dpa_x10 | 0.05 | as dpa | σ0 = 0.135 |

Our loss is twice the paper's, so a weight of 0.005 equals the paper's β = 0.01 for the wind setting.

## Results

| VAE | One rollout | Mean of 8 | Grid pattern (1 = none) |
|-----------------|-----------|---------|-----------------------|
| D4 VAE, unchanged | 0.137 | 0.108 | 1.38 |
| w0 (control) | 0.139 | 0.109 | 1.37 |
| dpa | 0.168 | 0.128 | 1.09 |
| dpa_x10 | 0.152 | 0.126 | 1.08 |

## What we learned

- **DPA removes the 8-pixel grid pattern** that the VAE leaves in the predictions.
- **It does not improve VRMSE yet.** Both DPA runs are worse than the control.
- **The comparison favours the control.** The DiT was trained on the old latents, and 100 steps is not enough
  to adapt fully to a changed latent space.
- **A fair test** would train a DiT from the released weights on each VAE, anchored to the released model. We
  skipped this for now in favour of pushforward training (report 12).

## Where

- Write-up: `docs/sds_anchoring_runs.md` in the repo.
- Runs: `magi1_outputs/srba/vae_sds_{w0,dpa,dpa_x10}/`.
- To reproduce: `jobs/jupiter/magi1/srba_vae_sds.sbatch` with the `--sds-*` options of `train_vae.py`
  (commit `c26a1b0`).
