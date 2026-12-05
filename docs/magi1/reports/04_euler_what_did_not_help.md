# 04 · Euler: ideas that did not help

Euler 256×256 · 28 Oct to 13 Nov 2026

## Question

Which training changes and physics constraints are worth carrying forward?

## Setup

- **Start:** the 8000-step model, VRMSE 0.286 on 500 test simulations (report 02).
- **Training changes:** each was trained and then scored on frames 10, 20, …, 90.
- **Physics constraints:** these were checked offline on existing rollouts, without training.

## Trained and scored

| Idea | Result | Verdict |
|------------------------------------------------------------|-------------------------------|-----------------------|
| MAGI-1's clean-chunk samples in training (8000 steps from scratch) | 0.319 vs 0.286 | worse |
| Restart at lr 1e-5, training shift 3 or 1 (+2000 steps) | 0.294 and 0.296 | worse |
| Noise on the context chunks, up to 0.25 std (+2000 steps) | 0.2848 vs 0.2842 without | no gain |
| Standardized latent space with per-channel loss weights | 0.281 vs 0.266 (31 simulations) | worse |
| Averaging checkpoints (no training) | +0.003 to +0.023 | worse |
| 128 sampler steps instead of 64 | 0.2806 vs 0.2792 | no gain, twice the time |
| 1 or 2 sampler steps instead of 4 | 0.285 and 0.234 vs 0.226 | worse |

## Checked offline

| Idea | Finding | Verdict |
|----------------------------------------------------|------------------------------------------------------------|---------------|
| Conserve the total of each field | at best 2% lower VRMSE; the domain is open | nothing to gain |
| Positivity; keep untouched regions fixed | 0% and 0.5% | nothing to gain |
| PDE residual as a loss | the true data misses the mass equation by 48 to 66% between saved frames | not usable |
| Entropy rule (p/ρ^γ never below its frame-0 minimum) | broken in 1% of pixels; repairing changes VRMSE by 0.0001 | nothing to gain |
| Predict the change from frame 0 (Harish) | same information for the model; the target is 1.2× larger than the latents | not trained |
| Weight the weak latent channels more | every latent channel affects the fields about equally | not trained |

## What we learned

- **Very little helped beyond the basics.** What did move the result:
  - longer training with a decaying learning rate (report 02);
  - the symmetry ensemble and training on 8 orientations (report 03).
- **Hard physics constraints do not pay off here.** The domain is open, so totals are not conserved, and the
  saved frames are too far apart for a residual loss.

## Where

`magi1_outputs/progress.md`, sections "DiT runs since 2026-10-28" and "What was tried and did not help".
