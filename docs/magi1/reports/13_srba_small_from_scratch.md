# 13 · SRBA: a 120M MAGI-1 trained from scratch

SRBA (trimmed 93-frame version), 60 test simulations · 18 Dec 2026

## Question

Pruning a large pretrained model did not work for Wan, but a 122M Wan trained from scratch matched the finetuned
1.4B on SRBA. Does the same hold for MAGI-1? Can a small MAGI-1 [1, 1, 10], trained from random weights, match the
finetuned 4.5B of report 12? A small model would make the next ideas cheap to try: longer pushforward chains,
more history frames, and Δt conditioning.

## Setup

- **Model:** MAGI-1's own architecture at 118M parameters: 12 layers of width 768, 6 attention heads of size 128
  (the 4.5B has 34 layers of width 3072). Same blocks and position encoding; still autoregressive.
- **Training from random weights:**
  - 10,000 steps, AdamW, learning rate 2e-4 with 500 warm-up steps and cosine decay.
  - A running average of the weights (EMA 0.999) is used for validation and saved as the model.
  - Data, VAE, conditioning (Mach, bubbles, shock direction), 8 orientations and batch size (512 pairs per step)
    are the same as in report 12.
- **Two speed fixes.** Without them a training step took 3.6 s instead of 0.2 s.
  - Attention: the frame pairs are packed into one sequence. Our MAGI-1 code ran one attention call per frame;
    now all frames of the same shape go into one call (same result, checked).
  - The VAE encodes the training frames in all 8 orientations once, before training, not in every step.
- **Cost:** 41 min of training on 4 GPUs (0.25 s per step); about 250 core-h including the evaluation.

## Results

| Model | One rollout | By Mach 1.3 / 1.7 / 2.1 | Mean of 8 |
|-----------------------------|-----------|-----------------------|---------|
| 4.5B, control (report 12) | 0.145 | 0.138 / 0.146 / 0.152 | 0.111 |
| 4.5B, pushforward (report 12) | 0.142 | 0.129 / 0.142 / 0.155 | 0.108 |
| **118M from scratch** | **0.115** | 0.101 / 0.109 / 0.134 | **0.092** |
| VAE round trip | 0.046 | | |

Speed on one GPU (NVIDIA GH200):

| Model | 30 rollouts at once | Per simulation | Training step (512 pairs, 4 GPUs) |
|------------------------------------|-------------------|--------------|---------------------------------|
| 4.5B (report 12) | 42 s | 1.4 s | 23 s (33 s with pushforward) |
| **118M from scratch** | **3 s** | **0.1 s** | **0.25 s** |
| 118M, 4 frames of history (report 17) | 4 s | 0.13 s | – |

A rollout goes from frame 0 to frame 90: encode frame 0, 9 model calls of 4 sampler steps, decode the 9 frames.
Times are from the validation during training, in whole seconds.

- **The small model is better, not just as good.**
  - One rollout: 0.115 against 0.145 for the 4.5B control, about 20% lower error. Mean of 8: 0.092 against
    0.111, about 16% lower.
  - It wins on 58 of the 60 test simulations for one rollout and on all 60 for the mean of 8.
- **Pretraining on natural video does not help here,** as Lars found for Wan.
- **It is about 14× faster to run and 90× faster to train.** Pruning gave much less: Lars's Wan cut to half its
  parameters ran only 1.28× faster in the model and 2–5% faster for a whole rollout, where the VAE dominates.
- **The direction input works:** rollouts in all 8 orientations score the same (0.116 on average).
- **Mach 2.1 is still the hardest case** (0.134).
- **Caveats:** one run with one setting and no tuning. Validation was still improving slowly at the end (best at
  step 9,500).
- **Next, with the fast model:** longer training or a larger model, deeper pushforward, more history frames per
  step, and Δt conditioning.

## Code

`magi_finetuning/train/train_onestep.py --arch s12x768 --ema 0.999 --lr 2e-4 --warmup 500 --steps 10000 --tf32
--compile --latent-cache <dir> --sims-per-micro 8 --d4-shock --start0-frac 0.3`, with `MAGI_DATASET=srba`. Model
sizes: `SMALL_DITS` in `magi_finetuning/dit.py`; batched attention: `magi_finetuning/compat.py`.

<!-- Jupiter only: build_reports.sh leaves everything from this line on out of the PDFs -->
## Videos on Jupiter

Mach 2.1, 5-bubble simulation unless named; truth, prediction and error of each field, frame by frame.

- Mach 1.3, 1 bubble: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/13_mach1.3_1_bubble.mp4`
- Mach 1.7, 3 bubbles: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/13_mach1.7_3_bubbles.mp4`
- Mach 2.1, 5 bubbles: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/13_mach2.1_5_bubbles.mp4`
- Mach 2.1, average of 8 rollouts (outliers dropped): `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/13_mach2.1_average_of_8.mp4`
