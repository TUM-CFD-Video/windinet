# MAGI-1 as a flow surrogate: introduction

Ishwar Govind · Oct to Dec 2026 · read this page first, then the summary and reports 01 to 12

## What this is

We finetune **MAGI-1**, an open video diffusion model (Sand AI, 2025), to predict 2D compressible flows. The
results are scored the same way as the WindiNet models. Everything starts from the released MAGI-1 weights; no
model is trained from scratch.

## MAGI-1 in brief

- **VAE.** A transformer autoencoder compresses video 8× in each spatial direction and 4× in time, into 16
  latent channels. A 256×256 frame becomes a 32×32×16 latent.
- **DiT.** A 4.5-billion-parameter diffusion transformer generates the latent video chunk by chunk (24 frames
  per chunk). Each chunk is conditioned on the chunks before it, so a video of any length can be rolled out.
- **Our changes.**
  - The VAE takes and returns 4 physical channels instead of RGB.
  - The text prompt is replaced by a few numbers, the simulation's parameters, through a small learned
    embedding.
  - All weights are then finetuned (no LoRA, except in two early runs).

## Data

| | Euler (WindiNet) | SRBA (shock–bubble) |
|------------|-----------------------------------------|------------------------------------------------|
| Physics | Euler multi-quadrant problems | a planar shock hitting 1 to 5 gas bubbles |
| Simulations | 4,500 train · 500 test | 240 train · 60 test |
| Fields | density, momentum x, momentum y, pressure | density, velocity x, velocity y, pressure |
| Conditioning | γ (10 values, 1.13 to 1.76) | Mach number (1.3, 1.7, 2.1), number of bubbles |
| Frames | 101 at 256×256 | 101, later the trimmed 93-frame version, 256×256 |

SRBA is the `FluidVerse/2D_SRBA_OOOO` dataset on Hugging Face.

## How results are scored

- **VRMSE:** RMSE per field divided by the field's standard deviation, in normalized units, then averaged over
  the fields. Lower is better; 0 is perfect.
- It is computed on frames 10, 20, …, 90, with the model rolled out from the true frame 0 only, then averaged
  over the test simulations. Some tables add RMSE, 1−SSIM and MLW, as in the WindiNet comparison table.
- **VAE round trip:** encode the true frames and decode them again. A model working in latent space cannot
  score better than this.

## Terms used in the reports

- **Video model:** MAGI-1 used as released, generating chunks of 24 frames (Euler, reports 02 to 04).
- **One-step model [N_in, N_out, stride]:** given N_in frames, predict N_out frames that are stride frames later.
  - [1, 1, 10] predicts frame t + 10 from frame t. Nine steps reach frame 90.
  - It is the same DiT, shown one clean chunk (frame t) and one chunk to generate (frame t + 10).
- **Rollout:** repeated prediction, where each step starts from the model's own previous output.
- **Teacher forced:** one prediction from the true previous frame instead.
- **Sampler steps:** denoising steps per prediction. We use 4 unless stated.
- **8 orientations (D4):** the flips and x/y swaps of the square. They leave the equations unchanged.
- **Mean of 8:** roll out from all 8 orientations of frame 0, map each rollout back, and average.

## Code and model

- Code: windinet repository, branch `dev-ishwar`, package `magi_finetuning/`. Its `README.md` has the detailed
  notes.
- Best SRBA model: `PretrainedVideoModels/magi1-4.5b-onestep-srba` on Hugging Face (private; ask for access).
