# 17 · SRBA: four input frames instead of one [4, 1, 10]

SRBA (trimmed 93-frame version), 60 test simulations · 18 to 19 Dec 2026

## Question

The one-step model [1, 1, 10] sees only the current frame, so after 9 steps it has no memory of how the flow was
moving. Does a model that sees the last four frames, [4, 1, 10], drift less over the rollout?

## Setup

- **Input:** frames t − 30, t − 20, t − 10 and t; the model predicts frame t + 10.
  - Frames before 0 are copies of frame 0 (the flow at rest, just before the shock arrives).
  - In a rollout the input is the model's own last four predictions (or frame 0 at the start).
- **Attention:** each frame is its own chunk and sees itself and the earlier frames of its example, as in
  MAGI-1's video generation.
- **Training from random weights:** the 118M model and the recipe of report 13 (10,000 steps, learning rate
  2e-4, 512 examples per step), so the comparison is at equal training.
- **Cost:** 3.3 h on 2 GPUs, 2.4 times the GPU time of the one-frame model (2.5 times as many chunks per
  example).

## Results

| Model, 10,000 steps each | One rollout | By Mach 1.3 / 1.7 / 2.1 | Mean of 8 | Fine velocity y (one / median) | Hardest simulation |
|------------------------|-----------|-------------------------|---------|------------------------------|------------------|
| **one input frame** | **0.115** | 0.101 / **0.109 / 0.134** | **0.092** | 0.76 / 0.60 | **0.202** |
| four input frames | 0.117 | **0.100** / 0.112 / 0.138 | 0.095 | 0.75 / 0.59 | 0.221 |

The one-frame model is that of report 13. The hardest simulation is the Mach 2.1, 5-bubble case of report 14.

## What we learned

- **Four input frames do not help at this training length.**
  - One rollout: 0.117 against 0.115. Mean of 8: 0.095 against 0.092.
  - The four-frame model is better on only 22 of the 60 simulations for one rollout and on 15 for the mean of 8.
  - The validation error at the end of training was also slightly higher (0.117 against 0.114).
- **The shape drift at Mach 2.1 does not go away.** The hardest simulation gets worse (0.221 against 0.202).
- **Fine detail is unchanged.**
- **Caveats:** one run, at equal training steps. A model with more input may need longer training, which made
  the largest difference for the one-frame model (report 15). We did not try the cheaper variant with only
  frame 0 and frame t as input.
- **Decision:** stay with one input frame.

## Code

`magi_finetuning/train/train_onestep.py --history 4 --latent-cache <dir>` with the options of report 13; the
grouping of frames and the attention ranges are in `magi_finetuning/onestep.py`.

<!-- Jupiter only: build_reports.sh leaves everything from this line on out of the PDFs -->
## Videos on Jupiter

Mach 2.1, 5-bubble simulation unless named; truth, prediction and error of each field, frame by frame.

- 4 frames of history: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/17_history_4_frames.mp4`
