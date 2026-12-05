# 03 · Euler: symmetry ensemble and training on 8 orientations

Euler 256×256 · 12 to 15 Nov 2026

## Question

The Euler equations and the open boundaries are unchanged by flips and by swapping x and y. Can we use that
symmetry at sampling time and in training?

## Setup

- **Ensemble:** roll out from each of the 8 flipped or swapped versions of frame 0, map each rollout back, and
  average. This needs no retraining but costs 8 rollouts (about 26 s per simulation).
- **D4 training:** continue the best model (report 02) for 6000 steps at lr 2e-6, with every sample in a random
  one of the 8 orientations.
- **Sampling:** 4 sampler steps throughout. This scores better than 64 steps and is 15× faster.

## Results

500 test simulations, best model from report 02:

| Prediction | VRMSE | RMSE | 1−SSIM | MLW |
|------------------------------|---------|---------|---------|--------|
| one sample | 0.240 | 0.029 | 0.028 | 63.9 |
| mean over the 4 flips | 0.204 | 0.025 | 0.022 | 57.1 |
| **mean over all 8 symmetries** | **0.199** | **0.024** | **0.021** | **54.9** |
| *Wan 256 (Harish)* | *0.234* | *0.028* | *0.025* | *51.2* |

The D4 training was scored on 31 test simulations only:

| | One sample | Mean of 8 |
|------|----------|---------|
| before | 0.226 | 0.189 |
| after | **0.217** | **0.173** |

## What we learned

- **The 8-way mean beats Wan on VRMSE, RMSE and 1−SSIM.** It improves 480 of the 500 simulations.
- **The mean is blurrier.** Its sharp gradients reach 0.78 of the truth's, against 0.97 for one sample.
  - A per-pixel median, or a mix of the mean's large scales with one sample's fine detail, recovers most of
    the sharpness. It keeps 79 to 91% of the gain.
- **Orientation matters more than the random seed.**
  - 4 flips beat 4 seeds (0.192 against 0.209).
  - 24% of the error is seed noise; the rest is the same for every seed.
- **Error builds up over the rollout.** When given the true earlier chunks, the model scores 0.148 instead of
  0.240. Each chunk adds about the same error of its own.
- **D4 training removed the memorization.** Training simulations got worse (0.189 to 0.214), while unseen
  simulations got better.

## Where

- Ensemble results: `dit_experiments/full_14000_plus10000_lr5e-6_fast_on_F3/eval_symmetry_mean_4steps/`.
- D4-trained run: `dit_experiments/full_24000_plus6000_lr2e-6_d4aug_on_F3/`.
