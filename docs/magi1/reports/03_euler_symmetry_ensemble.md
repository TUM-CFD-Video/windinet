# 03 · Euler: symmetry ensemble and training on 8 orientations

Euler · 12 to 15 Nov 2026

## Question

Flipping the domain or swapping x and y leaves the Euler equations and the open boundaries unchanged. Can we use
this at sampling time, and in training?

## Setup

- **Mean of 8 (no retraining):**
  - Transform frame 0 in each of the 8 ways (4 flips, each with and without the x/y swap).
  - Roll out from each, map the result back, and average the 8 predictions.
  - Cost: 8 rollouts, about 26 s per simulation.
- **Training on 8 orientations:** continue the best model of report 02 for 6000 steps at lr 2e-6, with every
  training sample shown in a random orientation.
- **Sampler:** 4 sampler steps throughout. This scored better than 64 steps and is about 15× faster.

## Results

All 500 test simulations, best model of report 02:

| Prediction | VRMSE | RMSE | 1−SSIM | MLW |
|--------------------------------|---------|---------|---------|--------|
| one sample | 0.240 | 0.029 | 0.028 | 63.9 |
| mean over the 4 flips | 0.204 | 0.025 | 0.022 | 57.1 |
| **mean over all 8 orientations** | **0.199** | **0.024** | **0.021** | **54.9** |
| *WindiNet Wan model* | *0.234* | *0.028* | *0.025* | *51.2* |

The model trained on 8 orientations was scored on 31 test simulations only:

| | One sample | Mean of 8 |
|------|----------|---------|
| before | 0.226 | 0.189 |
| after | **0.217** | **0.173** |

## What we learned

- **The mean of 8 beats the Wan model on VRMSE, RMSE and 1−SSIM.** It improves 480 of the 500 simulations.
- **The mean is blurrier than one sample.** Its sharpest gradients reach 0.78 of the truth's, against 0.97.
  - A per-pixel median, or the mean's large scales combined with one sample's fine detail, recovers most of the
    sharpness while keeping 79 to 91% of the gain.
- **The orientation matters more than the random seed.**
  - The 4 flips beat 4 random seeds (0.192 against 0.209).
  - Only 24% of the error changes with the seed.
- **The error comes from piling up over the rollout.** With the true earlier chunks as input, the error is 0.148
  instead of 0.240; each chunk adds about the same error of its own.
- **Training on 8 orientations removed the memorization.** Training simulations got worse (0.189 to 0.214)
  while unseen ones got better.

## Code

- Mean of 8: `magi_finetuning/eval/sampling_sweep.py --test-variants d4`.
- Training on 8 orientations: `finetune.py --latent-symmetries`.
