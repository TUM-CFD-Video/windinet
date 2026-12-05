# 04 · Euler: ideas that did not help

Euler · 28 Oct to 13 Nov 2026

## Question

Which training changes and physics constraints are worth keeping?

## Setup

- **Starting point:** the 8000-step video model, VRMSE 0.286 on the 500 test simulations (report 02).
- **Training changes:** each was trained and then scored on frames 10, 20, …, 90.
- **Physics constraints:** these were checked offline on existing predictions, without training.

## Trained and scored

| Idea | Result (VRMSE) | Verdict |
|------------------------------------------------------------|-------------------------------|-----------------------|
| MAGI-1's own training samples with clean chunks (8000 steps, from the released weights) | 0.319 vs 0.286 | worse |
| Continue at the full learning rate 1e-5, with training noise shift 3 or 1 (+2000 steps) | 0.294 and 0.296 | worse |
| Noise on the given earlier chunks, up to 0.25 std (+2000 steps) | 0.2848 vs 0.2842 without | no gain |
| Standardize each latent channel and weight its loss (+2000 steps) | 0.281 vs 0.266 (31 simulations) | worse |
| Average the weights of several checkpoints (no training) | 0.003 to 0.023 higher | worse |
| 128 sampler steps instead of 64 | 0.2806 vs 0.2792 | no gain, twice the time |
| 1 or 2 sampler steps instead of 4 | 0.285 and 0.234 vs 0.226 | worse |

## Checked offline

| Idea | Finding | Verdict |
|------------------------------------------------------------|------------------------------------------------------------|---------------|
| Force each field's total to its true value | at best 2% lower VRMSE; the domain is open, so totals change | nothing to gain |
| Force positivity; keep regions the waves have not reached unchanged | 0% and 0.5% | nothing to gain |
| Use the PDE residual as a loss | even the true data misses the mass equation by 48 to 66% between saved frames | not usable |
| Entropy rule: p/ρ^γ never drops below its frame-0 minimum | violated in 1% of pixels; repairing them changes VRMSE by 0.0001 | nothing to gain |
| Predict the change since frame 0 instead of the frame | no new information for the model; the target is 1.2× larger | not trained |
| Weight the weaker latent channels more | every latent channel affects the fields about equally | not trained |

## What we learned

- **Very little helped beyond the basics.** What did move the result:
  - longer training with a decaying learning rate (report 02);
  - averaging over the 8 orientations and training on them (report 03).
- **Hard physics constraints do not pay off on this data.** The domain is open, so totals are not conserved, and
  the saved frames are too far apart for a residual loss.

## Code

- Details and tables: `magi_finetuning/README.md`.
- Training options: `finetune.py --clean-chunks --context-noise --latent-prior --shift`.
