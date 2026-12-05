# 07 · SRBA: single-frame VAE

SRBA 256×256 · 19 to 25 Nov 2026

## Question

What VAE should the one-step SRBA models use? Each frame is encoded on its own, and the channels are density,
velocity x, velocity y and pressure.

## Setup

- **Design:** the F3 design from Euler (report 01):
  - wider decoder output and a small conv stack;
  - loss = VRMSE per channel;
  - 20× learning rate on the 4-channel layers.
- **Single frames:** each frame is repeated 4 times to fill one latent, with 8 frames per simulation per batch.
- **D4 version:** continues from the first VAE with each frame in a random one of the 8 orientations. The
  velocity channels stay in the shock's frame of reference: x along the shock's travel, y across it.

## Results

| VAE | Start | Steps | Validation VRMSE |
|-------------------------|--------------------|----------|----------------|
| from Euler F3 (cancelled) | Euler F3 VAE | 125 of 263 | 0.085 |
| single frames | released MAGI-1 VAE | 2000 | 0.046 |
| **D4, shock frame** | the single-frame VAE | +4000 | **0.041** |

The single-frame VAE was also scored on the test set: round trip 0.047 on 60 simulations, frames 10 to 90.

| Channel | Density | Velocity x | Velocity y | Pressure |
|-------|-------|----------|----------|--------|
| VRMSE | 0.052 | 0.028 | 0.076 | 0.032 |

## What we learned

- **The released VAE adapts to SRBA quickly.** We no longer need Euler's VAE as a starting point, and that run
  was stopped.
- **Velocity y is the hardest channel.** It is the small velocity across the shock, which matters most where
  the shock hits the bubbles.
- **The D4 VAE is used by every DiT from report 09 on.** It is also the VAE uploaded to Hugging Face.
- **It leaves an 8-pixel grid pattern in its reconstructions.** Report 11 tries to remove it.

## Where

- Runs: `magi1_outputs/srba/vae_frames/`, `vae_frames_d4/` and `vae_from_F3/`.
- Checkpoint: `magi1_vae_srba_frames_d4`.
