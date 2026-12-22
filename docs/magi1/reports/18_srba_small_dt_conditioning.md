# 18 · SRBA: one model for strides 5, 10 and 20 (Δt as an input)

SRBA (trimmed 93-frame version), 60 test simulations · 19 Dec 2026

## Question

So far every one-step model works with a single, fixed stride. Can one model handle several strides if it is given
the step size Δt as an input, and how good is it at stride 10 compared with the model trained only for stride 10?

## Setup

- **Δt as an input:** the number of frames between the input and the predicted frame (5, 10 or 20), given to the
  model next to Mach, bubbles and shock direction, through the same small embedding.
  - This is not the absolute time, which was ruled out in report 08: the model still does not know which frame it
    is at, only how far ahead to predict.
- **Training from random weights:** the 118M model and the recipe of report 13 (10,000 steps). The stride of each
  training example is drawn from 5, 10 and 20 with equal probability, so each stride gets a third of the examples.
- **Rollouts at three strides:** 18 steps of 5 frames, 9 steps of 10, 4 steps of 20.
  - Strides 5 and 10 are scored on frames 10, 20, …, 90.
  - Stride 20 can only reach frames 20, 40, 60 and 80, so the second table scores every model on these four
    frames only.
- **Cost:** 1.2 h on 2 GPUs.

## Results

| Model, 10,000 steps each | Stride | One rollout | By Mach 1.3 / 1.7 / 2.1 | Mean of 8 | Frames per step |
|------------------------|------|-----------|-------------------------|---------|---------------|
| **stride 10 only** | 10 | **0.115** | **0.101 / 0.109 / 0.134** | **0.092** | 10.0 |
| Δt input | 10 | 0.124 | 0.110 / 0.118 / 0.142 | 0.101 | 10.0 |
| Δt input | 5 | 0.133 | 0.120 / 0.127 / 0.152 | 0.107 | 5.0 |
| Δt input | 20 | 0.123 | 0.107 / 0.118 / 0.144 | 0.099 | 20.0 |

"Stride 10 only" is the model of report 13. Stride 20 is scored on frames 20–80 only. "Frames per step": the true
frame each prediction is closest to, fitted over the rollout (measured).

On the same true frames 20, 40, 60 and 80:

| Model, 10,000 steps each | Stride | Model calls | One rollout | Mean of 8 | Better than "stride 10 only" |
|------------------------|------|-----------|-----------|---------|-----------------------------|
| **stride 10 only** | 10 | 8 | **0.113** | **0.090** | – |
| Δt input | 10 | 8 | 0.122 | 0.099 | 2 of 60 simulations |
| Δt input | 20 | 4 | 0.123 | 0.100 | 1 of 60 simulations |

## What we learned

- **The model follows the Δt input exactly.** At strides 5, 10 and 20 each prediction matches the true frame 5,
  10 or 20 frames ahead, at every Mach number.
- **At stride 10 it is 8% worse** than the model trained only for stride 10 (0.124 against 0.115). It is worse on
  58 of the 60 simulations. It saw only a third as many stride-10 examples in the same 10,000 steps.
- **Twice as many steps cost little extra accuracy.** At stride 5 the rollout has 18 steps instead of 9, and the
  error is 8% higher than at stride 10 (0.133 against 0.124).
- **Half as many steps cost almost nothing.** On the same four frames, 4 steps of 20 are only 1% worse than 8
  steps of 10 with the same model (better on 27 of the 60 simulations). They do not beat the stride-10 model.
- **Caveat:** one run, at equal training steps. Longer training (report 15) may close the gap at stride 10.
- **Use:** one model gives frames every 5, 10 or 20 frames. For the best accuracy at stride 10, the dedicated
  model is still better.

## Code

`magi_finetuning/train/train_onestep.py --strides 5 10 20 --stride 10 --latent-cache <dir>` (`--stride` is the
validation stride); `magi_finetuning/eval/onestep_eval.py --stride 5` (or 20) rolls out at another stride.

<!-- Jupiter only: build_reports.sh leaves everything from this line on out of the PDFs -->
## Videos on Jupiter

Mach 2.1, 5-bubble simulation unless named; truth, prediction and error of each field, frame by frame.

- Stride 5: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/18_stride_5.mp4`
- Stride 10: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/18_stride_10.mp4`
- Stride 20: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/18_stride_20.mp4`
