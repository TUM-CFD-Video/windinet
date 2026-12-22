# 11 · SRBA: anchoring the VAE to the diffusion model (DPA)

SRBA, 60 test simulations · 1 to 2 Dec 2026

## Question

Diffusion-prior anchoring (DPA) adds a loss to VAE training: the frozen diffusion model scores how well it can
denoise the VAE's latents. Does this give latents that the DiT predicts better?

## Setup

- **All three VAEs:** continue the 8-orientation SRBA VAE (report 07) with the same recipe: 1000 steps, lr 1e-5,
  on the trimmed 93-frame data.
- **Anchor:** our best one-step DiT (report 09), frozen.
  - It denoises the latent of frame t + 10 given frame t.
  - The loss pushes the encoder towards latents the DiT finds easy.
  - The DPA paper anchors to the released, general-purpose model instead.
- **Test:** each VAE was paired with the best DiT, which was trained 100 more steps on that VAE's latents and
  then evaluated.

| VAE | Anchor weight | Noise levels in the anchor loss | Noise added before decoding |
|--------|-------------|------------------------------------------------------|---------------------------|
| control | 0 | – | none |
| DPA | 0.005 | half as in DiT training, half spread over a wide range | std 0.135 |
| DPA × 10 | 0.05 | as DPA | std 0.135 |

A weight of 0.005 equals the paper's β = 0.01 for wind data, because our loss is defined twice as large.

## Results

| VAE | One rollout | Mean of 8 | Grid artefact (1 = none) |
|----------------------------|-----------|---------|------------------------|
| 8-orientation VAE, unchanged | 0.137 | 0.108 | 1.38 |
| control | 0.139 | 0.109 | 1.37 |
| DPA | 0.168 | 0.128 | 1.09 |
| DPA × 10 | 0.152 | 0.126 | 1.08 |

"Grid artefact": the error's spectral power at the 8-pixel grid frequencies, relative to nearby frequencies.

## What we learned

- **DPA removes the 8-pixel grid artefact** that the VAE leaves in the predictions.
- **It does not improve VRMSE yet.** Both DPA versions are worse than the control.
- **The test favours the control.** The DiT had learned the old latents, and 100 steps is not enough to adapt to
  a changed latent space.
- **A fair test** would train a DiT from the released weights on each VAE, anchored to the released model. It was
  postponed in favour of pushforward training (report 12).

## Code

- `magi_finetuning/train/train_vae.py --sds-weight --sds-teacher --sds-mix 0.5 --sds-noise-floor`.
- Example job: `jobs/jupiter/magi1/srba_vae_sds.sbatch`.

<!-- Jupiter only: build_reports.sh leaves everything from this line on out of the PDFs -->
## Videos on Jupiter

Mach 2.1, 5-bubble simulation unless named; truth, prediction and error of each field, frame by frame.

- Control VAE: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/11_control.mp4`
- DPA VAE: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/11_dpa.mp4`
- DPA × 10 VAE: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/11_dpa_x10.mp4`
