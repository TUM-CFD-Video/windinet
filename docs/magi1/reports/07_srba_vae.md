# 07 · SRBA: a VAE for single frames

SRBA (101-frame version), 60 test simulations · 19 to 25 Nov 2026

## Question

The one-step models (reports 08 to 12) encode each frame on its own. What VAE should they use?

## Setup

- **Design:** the same as the final Euler VAE (report 01):
  - 16 extra decoder output values per pixel and a small conv stack;
  - loss = VRMSE per channel;
  - 20× learning rate on the new 4-channel layers.
- **Single frames:** a frame is repeated 4 times to fill one latent, because the VAE compresses 4 frames into
  one. Each batch takes 8 random frames per simulation.
- **8-orientation version:** continues from the first SRBA VAE with each frame in a random orientation.
  - The velocity channels are kept in the shock's frame: x along the shock's travel, y across it.
  - So a swap of x and y does not swap the velocity channels.

## Results

| VAE | Started from | Steps | Validation VRMSE |
|----------------------------------|--------------------|-----|----------------|
| from the Euler VAE (stopped early) | final Euler VAE | 125 | 0.085 |
| single frames | released MAGI-1 VAE | 2000 | 0.046 |
| **single frames, 8 orientations** | the single-frame VAE | +4000 | **0.041** |

The single-frame VAE on the test set (frames 10 to 90, 60 simulations): round-trip VRMSE 0.047.

| Channel | Density | Velocity x | Velocity y | Pressure |
|-------|-------|----------|----------|--------|
| VRMSE | 0.052 | 0.028 | 0.076 | 0.032 |

## What we learned

- **The released VAE adapts to SRBA quickly.** Starting from the Euler VAE brings no benefit, so that run was
  stopped.
- **Velocity y is the hardest channel.** It is the small velocity across the shock, which matters most where
  the shock hits the bubbles.
- **The 8-orientation VAE is used by every model from report 09 on.** It is the one published with the best
  model.
- **It leaves a faint 8-pixel grid pattern in its reconstructions.** Report 11 tries to remove it.

## Code

`magi_finetuning/train/train_vae.py --frames-per-sim 8`, plus `--d4-shock` for the 8-orientation version.
The test-set score comes from `magi_finetuning/eval/srba_vae_eval.py`.
