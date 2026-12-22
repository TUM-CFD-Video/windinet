# 16 · SRBA: deeper pushforward on the 118M model

SRBA (trimmed 93-frame version), 60 test simulations · 18 to 19 Dec 2026

## Question

Pushforward training (training on the model's own earlier predictions) helped the 4.5B a little (report 12), but
there it was limited to chains of 1 or 2 steps because training was slow. The 118M model is fast enough for chains
of up to 4 steps. Does deeper pushforward help more?

## Setup

- **Both models:** continue the 118M model of report 13 (10,000 steps) for 5,000 steps, learning rate 1e-4 with
  cosine decay, otherwise as in report 13.
- **Control:** plain training for these 5,000 steps.
- **Pushforward:**
  - For half of the training pairs, the input frame is replaced by the model's own prediction of it.
  - That prediction is a rollout of 1 to 4 steps (10 to 40 frames) from the true earlier frame. The number of
    steps is drawn anew for every batch.
  - No gradient flows through the rollout. The model learns to continue from its own, slightly wrong, frames.
- **Cost:** 3.1 h on one GPU for pushforward, 1.2 h for the control.

## Results

| Model | One rollout | By Mach 1.3 / 1.7 / 2.1 | Mean of 8 | Fine density / velocity y |
|------------------------------|-----------|-------------------------|---------|-------------------------|
| 10,000 steps (report 13) | 0.115 | 0.101 / 0.109 / 0.134 | 0.092 | 0.83 / 0.76 |
| + 5,000 steps, control | 0.109 | 0.094 / 0.103 / 0.128 | 0.087 | 0.84 / 0.78 |
| **+ 5,000 steps, pushforward** | **0.107** | **0.094 / 0.102 / 0.125** | **0.086** | 0.83 / 0.75 |

Fine detail of one rollout, as in report 14 (1 = all the truth's fine detail).

## What we learned

- **Deeper pushforward helps a little, similar to report 12.**
  - One rollout: 0.107 against 0.109 for the control, 1.7% lower. Mean of 8: 1.2% lower.
  - It is better than the control on 43 of the 60 simulations for one rollout and on 40 for the mean of 8.
- **The gain is largest at Mach 2.1** (2.4% lower). Pushforward wins on 14 of the 20 Mach 2.1 simulations for
  one rollout and on 16 for the mean of 8.
- **It keeps slightly less fine detail** than the control (velocity y 0.75 against 0.78).
- **It costs 2.7 times the training time.** For the same GPU time, plain training gives more: the 5,000 plain
  steps alone take the error from 0.115 to 0.109 (report 15).
- **Next:** pushforward only in the last part of a long training run, where plain training has levelled off.

## Code

`magi_finetuning/train/train_onestep.py --pushforward-frac 0.5 --pushforward-depth 4 --latent-cache <dir>` with
the options of report 13 (with the latent cache the earlier frames come from the stored, pre-encoded frames).

<!-- Jupiter only: build_reports.sh leaves everything from this line on out of the PDFs -->
## Videos on Jupiter

Mach 2.1, 5-bubble simulation unless named; truth, prediction and error of each field, frame by frame.

- Control (15,000 steps): `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/16_control.mp4`
- Pushforward (15,000 steps): `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/16_pushforward.mp4`
