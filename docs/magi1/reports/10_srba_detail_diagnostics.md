# 10 · SRBA: where is the fine detail lost?

SRBA (101-frame version) · 1 to 2 Dec 2026

## Question

Predictions look smoother than the truth. Is the detail lost in the VAE, in a single prediction, in the sampler,
or over the rollout?

## Setup

- **Model:** the best model of report 09.
- **Case:** a hard simulation (Mach 2.1, 5 bubbles), channel velocity y.
- **Fine detail:** spectral power at wavenumbers ≥ 32 cycles per domain, relative to the truth's, averaged over
  frames 10 to 90. **Error:** relative RMSE at frame 90.
- **Teacher forced:** one prediction from the true previous frame. **Rollout:** 9 predictions from frame 0.

## Results

| Prediction | Fine detail kept | Error at frame 90 |
|--------------------------------|----------------|-----------------|
| VAE round trip | 0.82 | 0.08 |
| teacher forced, 64 sampler steps | 0.72 | 0.30 |
| teacher forced, 4 sampler steps | 0.53 | 0.24 |
| rollout, 4 sampler steps | 0.47 | 0.67 |
| mean of 8 rollouts | 0.28 | – |

![Truth, VAE round trip, one step, rollout and mean of 8 at frame 90](figures/srba_detail_frame90.png)

*Frame 90 of the Mach 2.1, 5-bubble simulation. The VAE and a single step keep most detail; after 9 steps the shapes have drifted, and the mean of 8 is smooth.*


On the whole test set:

| Sampler steps | One rollout | Mean of 8 |
|-------------|-----------|---------|
| 4 | **0.137** | **0.108** |
| 32 | 0.159 | 0.115 |

## What we learned

- **Most of the error comes from errors piling up over the rollout.** One prediction has error 0.24; after nine
  it is 0.67.
- **More sampler steps give sharper but less accurate fields.** The extra fine structure is slightly misplaced,
  which VRMSE penalizes, so we keep 4 steps.
- **Guiding the model with an earlier, weaker checkpoint (autoguidance) had no effect.**
- **The mean of 8 removes most of the remaining detail.** That is the price of its lower error.
- **Decision:** next, train the model on its own predictions (pushforward, report 12), rather than on sharpness.

## Code

- Panels, spectra and videos: `magi_finetuning/eval/onestep_eval.py --panel-sims` (uses `eval/panel4.py`).
- Single-frame probe: `magi_finetuning/eval/detail_probe.py`.
- Sampler steps: `onestep_eval.py --sampler-steps`.

<!-- Jupiter only: build_reports.sh leaves everything from this line on out of the PDFs -->
## Videos on Jupiter

Mach 2.1, 5-bubble simulation unless named; truth, prediction and error of each field, frame by frame.

- One rollout, 4 sampler steps: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/10_one_rollout_4_steps.mp4`
- One rollout, 32 sampler steps: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/10_one_rollout_32_steps.mp4`
- Average of 8 rollouts (outliers dropped): `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/10_average_of_8.mp4`
