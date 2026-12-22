# 19 · SRBA: local detail error (LDE) as a training loss for the VAE decoder

SRBA (trimmed 93-frame version), 60 test simulations · 20 Dec 2026

## Question

LDE is a metric from Lars that measures lost fine detail. The VAE round trip alone scores 0.216, close to the
best model's 0.246 (report 15), so much of the detail error comes from the VAE. Does training its decoder on LDE
help?

## Setup

- **LDE:** take the detail finer than about 2 pixels, measure its local strength, and compare it with the truth's.
  0 means equally strong detail everywhere; blur and false detail both raise it. Small shifts hardly count.
- **Training:** only the decoder of the VAE of report 07, for 600 steps. The loss is the usual one plus LDE with
  weight 0 (control), 0.2, 0.4 or 0.6.
- **The encoder is frozen,** so the 118M model of report 15 works with every new decoder without retraining.
- **Cost:** 1.3 h on 4 GPUs including the scoring, about 370 core-h.

## Results

Each cell is VRMSE / LDE, lower is better for both.

| Decoder | VAE round trip | One rollout | Mean of 8 |
|--------------------|-----------------|-----------------|-----------------|
| Before (report 07) | 0.0460 / 0.216 | 0.0957 / 0.246 | 0.0768 / 0.188 |
| LDE weight 0 (control) | **0.0443** / 0.204 | **0.0949** / 0.234 | **0.0764** / 0.188 |
| LDE weight 0.2 | 0.0473 / 0.185 | 0.0975 / 0.220 | 0.0771 / 0.156 |
| LDE weight 0.4 | 0.0483 / 0.185 | 0.0981 / 0.219 | 0.0776 / 0.147 |
| LDE weight 0.6 | 0.0490 / **0.178** | 0.0986 / **0.212** | 0.0780 / **0.146** |

![Density at frame 90 of the Mach 2.1, 5-bubble simulation: the true frame and the model's prediction, each decoded with LDE weight 0, 0.2 and 0.6](figures/srba_vae_lde_frame90.png)

*Density at frame 90 of the Mach 2.1, 5-bubble simulation. Top: the true frame, encoded once and decoded by each
decoder (the decoder alone). Bottom: one rollout of the 118M model of report 15, decoded by each decoder.*

## What we learned

- **The loss works, at a small cost in accuracy.** At weight 0.2, LDE falls by 6% for one rollout and 17% for the
  mean of 8 against the control. VRMSE rises by 2.7% and 0.9%, and is worse on all 60 simulations.
- **0.2 is the best trade-off.** Higher weights lower LDE only a little further and cost more accuracy.
- **In the pictures the gain is modest,** for the true frame and for a prediction alike. Edges and thin filaments
  get sharper, but the smallest specks of the truth are missing for every decoder, and no decoder can move a
  misplaced bubble. On the prediction shown, weight 0.2 lowers LDE by 8% (velocity y) to 34% (pressure) at 2%
  higher VRMSE.
- **It helps where there is detail to recover.** For one rollout at weight 0.2, LDE falls by 18% at Mach 2.1 but
  rises by 3% at Mach 1.3. Density, velocity x and pressure improve; velocity y gets worse on average (0.326 to
  0.365), mostly at Mach 1.3, where it has little fine detail.
- **The learning rate was too high.** All four runs, the control too, first got much worse (validation LDE from 0.16
  to 0.7 or more) and recovered only in the last 100 to 200 steps, still improving. So no decoder is final yet.
- **Next:** repeat weights 0 and 0.2 with a lower learning rate.

## Code

`magi_finetuning/train/train_vae.py --train decoder --init-from <VAE> --lde-weight W` trains a decoder;
`magi_finetuning/eval/onestep_eval.py --vae-ckpt <new VAE> --ensemble-d4 --detail-metrics` scores a model with it.

<!-- Jupiter only: build_reports.sh leaves everything from this line on out of the PDFs -->
## Videos on Jupiter

Mach 2.1, 5-bubble simulation unless named; truth, prediction and error of each field, frame by frame.

- Decoder with LDE weight 0 (control): `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/19_lde_weight_0.mp4`
- LDE weight 0.2: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/19_lde_weight_0.2.mp4`
- LDE weight 0.6: `/e/scratch/e-dev-2026d09-262/ig_work/magi1_outputs/srba/report_videos/19_lde_weight_0.6.mp4`
