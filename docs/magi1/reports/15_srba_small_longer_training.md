# 15 · SRBA: training the 118M model longer

SRBA (trimmed 93-frame version), 60 test simulations · 18 to 19 Dec 2026

## Question

The validation error of the 118M model (report 13) was still falling when its 10,000 training steps ended. How
much does it gain from 20,000 more steps?

## Setup

- **Start:** the 118M one-step model [1, 1, 10] of report 13 after 10,000 steps.
- **Continued training:** 20,000 more steps (30,000 in total).
  - New learning-rate schedule: 1e-4 after 200 warm-up steps, cosine decay to 1e-6.
  - Everything else as in report 13: the weight average (EMA 0.999), 512 pairs per step, 8 orientations,
    Mach, bubbles and shock direction as inputs.
- **Shorter run for comparison:** 5,000 more steps (15,000 in total), with the same schedule.
- **Cost:** 4.6 h on one GPU for the 20,000 steps. This ran on one node together with reports 16 to 18, about
  1,390 core-h for all four.

## Results

| Model | One rollout | By Mach 1.3 / 1.7 / 2.1 | Mean of 8 | Fine velocity y (one / median) | CRPS |
|----------------------|-----------|-------------------------|---------|------------------------------|----------|
| 4.5B, pushforward | 0.142 | 0.129 / 0.142 / 0.155 | 0.108 | | |
| 118M, 10,000 steps | 0.115 | 0.101 / 0.109 / 0.134 | 0.092 | 0.76 / 0.60 | 0.0029 |
| 118M, 15,000 steps | 0.109 | 0.094 / 0.103 / 0.128 | 0.087 | 0.78 / 0.63 | 0.0027 |
| **118M, 30,000 steps** | **0.096** | **0.082 / 0.091 / 0.114** | **0.077** | **0.82 / 0.68** | **0.0024** |
| VAE round trip | 0.046 | | | | |

The first two rows are the models of reports 12 and 13.

![Validation error during training](figures/srba_118m_val_curve.png)

*Validation error (30 simulations, one rollout) over training: the first run of report 13, then the restart.*

## What we learned

- **Training longer gives a large and consistent gain. This is now the best SRBA model.**
  - One rollout: 0.096 instead of 0.115, 17% lower. Mean of 8: 0.077 instead of 0.092, 17% lower.
  - It is better on all 60 test simulations, for one rollout and for the mean of 8.
  - Against the 4.5B with pushforward (report 12), the error is about a third lower for one rollout (0.096
    against 0.142) and 29% lower for the mean of 8 (0.077 against 0.108).
- **Every Mach number gains, Mach 2.1 too** (0.134 to 0.114). The hardest simulation (Mach 2.1, 5 bubbles)
  improves from 0.202 to 0.188.
- **The model also keeps more fine detail** (velocity y 0.76 to 0.82 for one rollout), and CRPS falls by 16%.
- **The gain is levelling off.** The validation error was lowest at step 28,000 (0.097) and flat in the last
  4,000 steps, where the learning rate had decayed.

## Code

`magi_finetuning/train/train_onestep.py --arch s12x768 --init-from <10k checkpoint> --lr 1e-4 --warmup 200
--steps 20000` with the options of report 13.

`jobs/jupiter/magi1/srba_packed_lanes.sbatch` ran reports 15 to 18 together on one node.

<!-- Jupiter only: build_reports.sh leaves everything from this line on out of the PDFs -->
## Videos on Jupiter

Mach 2.1, 5-bubble simulation unless named; truth, prediction and error of each field, frame by frame.

- One rollout, 10,000 vs 30,000 steps at 4 and 32 sampler steps: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/15_10k_vs_30k_one_rollout.mp4`
- Median of 8, the same: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/15_10k_vs_30k_median_of_8.mp4`
- 30,000 steps, one rollout with its error: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/15_30k_one_rollout.mp4`
