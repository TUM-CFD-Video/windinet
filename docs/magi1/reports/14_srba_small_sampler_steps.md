# 14 · SRBA: sampler steps for the 118M model

SRBA (trimmed 93-frame version), 60 test simulations · 18 Dec 2026

## Question

The 118M model of report 13 still loses fine detail: thin density filaments are missing by frame 90. For the 4.5B,
more sampler steps gave sharper but less accurate fields (report 10). Does the same hold for the small model, or
would more sampler steps recover the missing detail?

## Setup

- **Model:** the 118M one-step model [1, 1, 10] of report 13, unchanged.
- **Sampler steps:** 4, 16, 32 and 64 denoising steps per prediction, each scored on the whole test set.
- **Scored for three predictions:** one rollout, the per-pixel median of the 8 orientation rollouts, and their
  mean (the mean of 8).
- **Fine detail:** spectral power at wavenumbers ≥ 32 cycles per domain, relative to the truth's (1 = all the
  truth's fine detail, below 1 = smoothed), as in report 10.
- **CRPS:** how well the 8 orientation rollouts, taken as an ensemble, cover the truth (lower is better).
- **Cost:** 11 min on 4 GPUs, about 50 core-h.

## Results

| Sampler steps | One rollout | Fine density / velocity y (one rollout) | Median of 8 | Fine density / velocity y (median) | Mean of 8 | CRPS |
|-------------|-----------|---------------------------------------|-----------|----------------------------------|---------|------|
| **4** | **0.115** | 0.83 / 0.76 | **0.095** | 0.76 / 0.60 | **0.092** | 0.0029 |
| 16 | 0.120 | 0.86 / 0.80 | 0.096 | 0.76 / 0.61 | 0.093 | 0.0029 |
| 32 | 0.126 | 0.87 / 0.84 | 0.098 | 0.76 / 0.60 | 0.095 | 0.0029 |
| 64 | 0.132 | 0.88 / 0.87 | 0.100 | 0.75 / 0.60 | 0.096 | 0.0029 |

![Frame 90 of the Mach 2.1, 5-bubble simulation, density: truth and 4, 32 and 64 sampler steps](figures/srba_118m_sampler_steps_frame90.png)

*Frame 90 of the Mach 2.1, 5-bubble simulation, density, zoomed on the 64 × 64 window with the finest structure.
Top: one rollout. Bottom: median of 8.*

## What we learned

- **More sampler steps make one rollout sharper but less accurate,** as for the 4.5B. From 4 to 64 steps the fine
  detail rises from 0.83 to 0.88 (density) and from 0.76 to 0.87 (velocity y), but the error grows by 15%.
  At Mach 2.1 it grows from 0.134 to 0.156.
- **The median and the mean of 8 gain no detail at all,** and their error also grows slightly.
- **CRPS barely changes** (0.0029 at every step count).
- **The remaining error is in the shapes.** At frame 90 the thin ribbon of the truth has become a wider clump, and
  more sampler steps do not change the shape, only its texture.
- **Decision:** keep 4 sampler steps. Better shapes have to come from training (reports 15 to 18).

## Code

`magi_finetuning/eval/onestep_eval.py --sampler-steps N --ensemble-d4 --detail-metrics`, then
`magi_finetuning/eval/sampler_steps.py` for the table, the zoom panels and side-by-side videos.

<!-- Jupiter only: build_reports.sh leaves everything from this line on out of the PDFs -->
## Videos on Jupiter

Mach 2.1, 5-bubble simulation unless named; truth, prediction and error of each field, frame by frame.

- One rollout, 4 / 32 / 64 sampler steps side by side: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/14_one_rollout_by_steps.mp4`
- Median of 8, 4 / 32 / 64 sampler steps side by side: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/14_median_of_8_by_steps.mp4`
