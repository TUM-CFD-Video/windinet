# Experiments

Field adapter → Wan 2.1 VAE → Wan 2.1 DiT as a surrogate for 2D compressible flow.

Metric: VRMSE, per-field RMSE divided by the field's std, mean over fields and test sims; lower is better.

- srba_oooo (shock-bubble, current): 60 test sims, every 4th frame from 12 to 100, rollout from frame 0, one sample, 5 steps;
  "2nd-frame" rows are an earlier chain at every 2nd frame (frames 10–96) and compare only with each other.
- eulermq (Euler multi-quadrant, older): 500 test sims, every 2nd frame from frame 10, 2 sampling steps. Rows marked †
  use an older scoring from frame 0 (about 0.02 lower) and compare only within the row.

## Best models (srba_oooo)

Runs under `results/wan/srba_oooo/`; DiT test numbers in each run's `bench_steps5_eta1` folder. All three Wan models
use the VAE `vae/res256/quad/s4` (one Wan VAE for all four fields, every 4th frame).

| model | params | rollout | VAE alone | run |
|---|---|---|---|---|
| Mini-Wan B, sliced from pretrained Wan (3 seeds) | 122 M | 0.0884 (0.0877–0.0894) | 0.0425 | `dit/res256/quad/select/b{,_seed1,_seed2}` |
| Mini-Wan B, random init (2 seeds) | 122 M | 0.0889 (0.0887–0.0891) | 0.0425 | `dit/res256/quad/scratch/b{,_seed1}` |
| Wan 2.1 DiT, fine-tuned | 1.42 B | 0.0910 | 0.0425 | `dit/res256/quad/s4` (update 13000) |
| LoLA, fine-tuned from its Euler weights (baseline, 16 steps) | – | 0.0862 | 0.0308 | `$LOLA/runs/eval_c80/test` |

- `$LOLA` = `/scratch/project_465003416/lc_work/lola/srba` (outside the repo); setup in [srba_oooo.md](srba_oooo.md#lola-baseline).
- eulermq best: `results/wan/eulermq/dit/res256/pairs/unrolled/unrolled2`, 0.231 at 2 steps, 0.228 at 5 steps ([dit/README.md](dit/README.md)).

## Main findings

- Our best rollout, a 122 M Mini-Wan (0.0884, mean of 3 seeds), is 2.6 % behind fine-tuned LoLA (0.0862).
- The 122 M Mini-Wan matches the fine-tuned 1.42 B Wan (0.0889 vs 0.0910); slicing it from pretrained Wan instead of random init is within seed noise.
- LoLA needs its pretraining: from scratch it reaches 0.126 vs 0.086 fine-tuned.
- The gap to LoLA is the autoencoder: VAE alone 0.0425 vs 0.0308, while against their own VAE's decoding our DiTs
  score 0.076 (Mini-Wan) and 0.080 (1.42 B Wan) vs LoLA's 0.080.
- Decoder attention, an extra decoder block, frame stacking and 2000 more VAE updates move the VAE by at most 0.0005;
  the decoder arms leave the rollout at 0.0907.
- Predicting frame-to-frame changes failed every time it was tried (VAE 0.192 vs 0.047, DiT 0.384 vs 0.122; eulermq 0.282 vs 0.232).
- Averaging 16 rollouts improves ours by 1.4 % and LoLA's by 17 %: our samples vary little (2nd-frame model).

## srba_oooo: worked

Runs under `results/wan/srba_oooo/`, numbers from their `metrics.json`.

| tested | result vs control | verdict | run | doc |
|---|---|---|---|---|
| VAE trained at every 4th frame vs the every-2nd-frame VAE applied there (whole trajectory) | 0.049 vs 0.079 | helps | `vae/res256/pairs/s4` vs `vae/res256/pairs/full/stride4` | – |
| VAE: one VAE for all four fields vs two VAEs of two fields (lr 1e-4 vs 1e-5) | 0.0425 vs 0.0453 | helps (small) | `vae/res256/quad/s4` vs `vae/res256/pairs/s4_16k` | – |
| VAE: 16000 instead of 8000 updates (two-VAE model) | 0.0453 vs 0.0502 | helps | `vae/res256/pairs/s4_16k` | – |
| DiT: 122 M Mini-Wan from random init vs fine-tuned 1.42 B Wan | 0.0889 vs 0.0910 | helps (small) | `dit/res256/quad/scratch/b{,_seed1}` | – |
| DiT on the four-field latents vs the two-VAE latents (1.42 B Wan) | 0.0910 vs 0.0920 | helps (small) | `dit/res256/quad/s4` vs `dit/res256/pairs/s4` | – |
| DiT: feed-forward dropout 0.1 vs none (Mini-Wan) | 0.0891 vs 0.0931 | helps | `dit/res256/quad/scratch/b_drop0` | – |
| DiT: lowest-validation checkpoint (update 13000) vs first plateau (3000) | 0.0910 vs 0.0945 | helps | `dit/res256/quad/s4/bench_step3000_steps5_eta1` | – |
| 2nd-frame VAE: encoder and decoder trained vs decoders only | 0.047 vs 0.067 | helps | `vae/res256/pairs/full/test` vs `2dec_clip33/stride2` | – |
| 2nd-frame DiT: started from the eulermq DiT vs original Wan | 0.096 vs 0.100 | helps (small) | `dit/res256/pairs/recipe/eulermq16k` | [srba_oooo.md](srba_oooo.md) |

## srba_oooo: no effect or worse

| tested | result vs control | verdict | run | doc |
|---|---|---|---|---|
| LoLA diffusion model from scratch (50k updates) vs fine-tuned | 0.126 vs 0.086 | worse | `$LOLA/runs/eval_c80_scratch/test` | – |
| 2nd-frame DiT predicting latent changes instead of latents (2 steps) | 0.384 vs 0.122 | worse | `dit/res256/pairs/delta` vs `recipe/wan16k` | – |
| 2nd-frame VAE encoding frame-to-frame changes in physical space | 0.192 vs 0.047 | worse | `vae/res256/pairs/delta/test` | – |
| VAE with 32 latent channels, pressure in the new 16, vs two VAEs | 0.0714 vs 0.0502 | worse | `vae/res256/quad32/s4` | – |
| DiT: Mini-Wan S (31 M) vs B (122 M), random init | 0.0973 vs 0.0891 | worse | `dit/res256/quad/scratch/s` | – |
| DiT: Mini-Wan sliced from pretrained Wan vs random init (3 vs 2 seeds) | 0.0877–0.0894 vs 0.0887–0.0891 | inconclusive | `dit/res256/quad/select/b*` | – |
| VAE: attention block or extra residual block in the decoder vs neither | 0.0414 / 0.0413 vs 0.0413 | no effect | `vae/res256/quad/s4/dec_{attn,res,control}` | – |
| VAE: the four frames of a latent step stacked as channels | 0.0423 / 0.0425 vs 0.0420 | no effect | `vae/res256/quad/s4/{stack_in,stack,ctrl}` | – |
| 2nd-frame DiT: mean of 16 rollouts vs one (LoLA: 0.071 vs 0.086) | 0.095 vs 0.096 | no effect | `dit/res256/pairs/recipe/eulermq16k/bench_steps5_eta1_ens16` | [srba_oooo.md](srba_oooo.md) |

Minor arms, all no effect: Mini-Wan B with 12 evenly spaced pretrained blocks vs the first 12, 0.0905 vs 0.0894
(`dit/res256/quad/select/b_spaced`); weight EMA 0.999 vs none, 0.0891 vs 0.0889 (`scratch/b_ema0`); lr 1e-4 vs 2e-4,
0.0899 vs 0.0891 (`scratch/b_lr1e-4`); 2nd-frame unrolled stage, 0.096 vs 0.096 (`dit/res256/pairs/recipe/eulermq16k/unrolled`);
32-channel VAE with its 16 extra channels replaced by their mean, 0.0706 vs 0.0702 (`vae/res256/quad32/s4/zero_extra`).

Physics checks (`*_physics`, `eval_physics` folders): front speed and conservation match the truth for every model.
Disturbance of the quiet air ahead of the shock: LoLA 1.5 %, four-field VAE / DiT 7.3 / 7.7 %, two-VAE 16.5 / 17.4 %.

## eulermq: worked

Runs under `results/wan/eulermq/`.

| tested | result vs control | verdict | run | doc |
|---|---|---|---|---|
| Field adapter: learned colour mix vs plain z-score (frozen VAE, single frames) | 0.068 vs 0.145 | helps | `results/field_adapter/20_wan_roundtrip/wan_pairs_2000` | [ablations.md](field_adapter/ablations.md) |
| VAE: (ρ, p) and (m_x, m_y) as two images vs ρ, m_x, m_y as one | 0.073 vs 0.111 | helps | `vae/res256/pairs/two_stage_test500` | [vae/baselines.md](vae/baselines.md) |
| DiT: trained on all 8 rotations and flips of the domain † | 0.247 vs 0.281 | helps | `dit/res256/pairs/recipe/stage3_d4` | [dit/README.md](dit/README.md) |
| VAE: encoder and decoder trained vs decoders only (100 sims) | 0.080 vs 0.098 | helps | `vae/res256/pairs/full/stage2` | [vae/baselines.md](vae/baselines.md) |
| DiT: half of each batch trained on its own sampler output (unrolled) | 0.232 vs 0.247 | helps | `dit/res256/pairs/unrolled/unrolled` | [dit/README.md](dit/README.md) |
| VAE: decoders on 33-frame clips vs 5-frame clips | 0.060 vs 0.072 | helps | `vae/res256/pairs/2dec_clip33` | [vae/baselines.md](vae/baselines.md) |
| Decoders fine-tuned on DiT rollouts (partly blur) † | 0.220 vs 0.232 | helps | `vae/res256/pairs/2dec_clip33/rollouts/rmse_h1` | [vae/baselines.md](vae/baselines.md) |
| DiT: 512² instead of 256² (5 steps) † | 0.241 vs 0.251 | helps | `dit/res512/pairs/stage4` | [dit/README.md](dit/README.md) |
| Per-frame U-Net corrector applied to DiT rollouts † | 0.224 vs 0.232 | helps (small) | `dit/corrector/final_ar` | [dit/README.md](dit/README.md) |
| DiT: 5 stochastic sampling steps vs 2 deterministic | 0.228 vs 0.232 | helps (small) | `dit/res256/pairs/unrolled/unrolled/bench_steps5_eta1` | [dit/sampling.md](dit/sampling.md) |

## eulermq: no effect or worse

| tested | result vs control | verdict | run | doc |
|---|---|---|---|---|
| VAE: all four fields in one VAE vs two images | 0.164 vs 0.080 | worse | `vae/res256/quad/full9/clip33` | [vae/quad.md](vae/quad.md) |
| DiT: predicting latent changes instead of latents | 0.282 vs 0.232 | worse | `dit/res256/pairs/unrolled/delta` | [dit/README.md](dit/README.md) |
| DiT: 50 deterministic sampling steps vs 2 | 0.271 vs 0.232 | worse | `dit/res256/pairs/unrolled/unrolled/bench_steps50` | [dit/sampling.md](dit/sampling.md) |
| DiT: every 4th frame vs every 2nd | 0.290 vs 0.270 | worse | `dit/res256/pairs/stage4/stride4` | [dit/README.md](dit/README.md) |
| DiT: rollout in 7-latent autoregressive windows (5 steps) † | 0.288 vs 0.251 | worse | `dit/res256/pairs/stage4/ar7` | [dit/README.md](dit/README.md) |
| DiT: Diffusion Forcing (noisy history frames) | 0.285 vs 0.270 | worse | `dit/res256/pairs/stage4/forcing` | [dit/README.md](dit/README.md) |
| DiT: one field per latent stream vs field pairs (5 steps) † | 0.264 vs 0.247 | worse | `dit/res256/singles/stage1_d4` | [dit/README.md](dit/README.md) |
| DiT: pruned to half the parameters (705 M) and distilled; 1.28× faster | 0.243 vs 0.231 | worse | `dit/res256/pairs/pruned/inner_c2_f3776/long` | [dit/pruning.md](dit/pruning.md) |
| DiT: two clean context frames vs one (scored on frames 57–100) | 0.463 vs 0.467 | no effect | `dit/res256/pairs/stage4/ctx2` | [dit/README.md](dit/README.md) |

Minor arms, under `dit/res256/pairs/` ([dit/README.md](dit/README.md)): 16000 more updates at lr 1e-5 0.244 vs 0.254
(`stage4/d4_lr1e-5`); one learned noise draw shared by all sims 0.228 vs 0.231 (`unrolled/unrolled2/learned_noise`);
L1 + gradient loss on the decoded estimate 0.263 vs 0.270 (`pixel_loss/pixel_2x`); loss weighted to fronts, or to late
frames and hard sims, no effect (`unrolled/unrolled2/{detail5,late_hard}`).

Reference: Clawpack started from the true frame 0 reaches 0.167 on frames 57–100 against the DiT's 0.467, so most DiT
error is model error, not chaos (100 sims, `/scratch/project_465003416/lc_work/scratch_tests/solver_floor/`).

## Not run or open

- Single-frame VAE (no time compression): zero-shot 0.039 vs 0.079 (`results/wan/srba_oooo/vae/res256/pairs/full/stride4_frame`); training not run.
- Transformer VAE: literature only, judged unlikely to beat 0.042 (`research_week48/transformer_vae.md`).
- VAE that packs all 97 frames into the same latent: literature only, predicted 20–40 % worse (`research_week48/vae_internal_stride.md`).
- Physics (PDE residual) as loss or guidance: rejected, the truth's own residual is large at every 4th frame and blur scores better (`research_week48/pde_residual.md`); kept as a metric.
- Training against the frozen pretrained DiT: not run; its loss on our latents (four-field 0.284, two-VAE 0.044) does
  not predict which latents train the better DiT (`research_week48/dpa/prior_loss.json`).
- Not run: Mini-Wan M (282 M), unrolled stage of the latent-change DiT. Parked: LoRA. Discarded: solver-guided inputs.

`research_week48` = `/scratch/project_465003416/lc_work/scratch_tests/research_week48/` (outside the repo).
