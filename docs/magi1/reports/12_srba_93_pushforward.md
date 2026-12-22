# 12 · SRBA: trimmed 93-frame data and pushforward training

SRBA (trimmed 93-frame version), 60 test simulations · 3 to 4 Dec 2026

## Question

The main error is errors piling up over the rollout (report 10). Does training the model on its own predictions
(pushforward, Brandstetter et al. 2022) make rollouts more stable? These are also the first results on the trimmed
data.

## Setup

- **Data:** the trimmed 93-frame SRBA version.
  - Frame 0 is the last frame before the shock arrives, and the shock is visible from frame 1.
  - The identical frames at rest that caused trouble in reports 08 and 09 are gone.
- **Both models:** continue the best model of report 09 for 300 steps at lr 1e-5, with the 8-orientation VAE.
- **Control:** the same training as before, on the new data.
- **Pushforward:**
  - For half of the training pairs, the input frame is replaced by the model's own prediction of it, made 1 or
    2 steps (10 or 20 frames) earlier.
  - No gradient flows through that prediction. The model learns to correct its own errors.
  - Training costs 33 s per step instead of 22 s.

## Results

| Model | One rollout | By Mach 1.3 / 1.7 / 2.1 | Mean of 8 |
|---------------|-----------|-----------------------|---------|
| control | 0.145 | 0.138 / 0.146 / 0.152 | 0.111 |
| **pushforward** | **0.142** | 0.129 / 0.142 / 0.155 | **0.108** |
| VAE round trip | 0.046 | | |

## What we learned

- **Pushforward helps a little, and the gain is consistent.**
  - The mean of 8 is better on 49 of the 60 simulations.
  - For one rollout the gain is small: 0.003 ± 0.002.
- **The gain is largest at Mach 1.3.** Mach 2.1 did not improve.
- **No rollout failed** in any orientation.
- **This is the best SRBA model.** It is published with its VAE and a README on Hugging Face:
  `PretrainedVideoModels/magi1-4.5b-onestep-srba` (private; ask for access).
- **Next:**
  - stronger pushforward: longer chains of own predictions, more pairs, longer training;
  - then one model for several strides, given the step size Δt as an input.

## Code

`magi_finetuning/train/train_onestep.py --pushforward-frac 0.5 --pushforward-depth 2`, with
`MAGI_DATASET=srba` (the trimmed data; `srba101` is the old version).

<!-- Jupiter only: build_reports.sh leaves everything from this line on out of the PDFs -->
## Videos on Jupiter

Mach 2.1, 5-bubble simulation unless named; truth, prediction and error of each field, frame by frame.

- Control: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/12_control.mp4`
- Pushforward: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/12_pushforward.mp4`
