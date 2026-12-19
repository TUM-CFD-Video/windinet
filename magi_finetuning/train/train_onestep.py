"""Finetuning of MAGI-1 4.5B as a one-step model [1, 1, s] (magi_finetuning/onestep.py), from the RELEASED
MAGI-1 weights. Full (default): the full-FT recipe of the Euler runs (train_full.py: fp32 master weights computed
in bf16, 8-bit AdamW, gradient checkpointing, effective batch 32 samples, lr 1e-5 cosine to 1e-8, grad clip 1).
--lora-rank R: the LoRA recipe of train_lora.py instead (rank-R adapters on the attention layers, fp32, AdamW,
default lr 1e-4); the conditioning embedding is trained in both. LoRA checkpoints hold the trained weights only.

The dataset is datasets.active() (MAGI_DATASET). One sample = one sim of the train split with --pairs random pairs
(frame t, frame t + s), t uniform in 0..100 - s, packed into one sequence; the frames are encoded alone by the
frozen single-frame VAE (--vae-ckpt, train_vae.py --frames-per-sim). Conditioning: the dataset's scalars (SRBA:
Mach number and bubble count; Euler: gamma), plus with --time-scalar the given frame's index / 100.

Every --eval-every steps GPU 0 rolls out the --eval-sims val sims from frame 0 (4 Euler steps per step, shift 5)
and scores the VRMSE on frames 10, 20, ..., 90 (normalized, clamped, mean over fields and sims); the best is kept
as full_best.safetensors (bf16 weights) next to full_step<N> every --save-every steps. --max-minutes stops cleanly
with a resume state (--resume continues).

--arch NAME: a small MAGI-1 DiT (dit.SMALL_DITS, e.g. s12x768 = 118M) trained FROM SCRATCH instead of finetuning
the 4.5B: random init (dit.init_from_scratch), fp32 AdamW, no gradient checkpointing, default lr 2e-4 (with --warmup
and the cosine), usually with --ema (validation and checkpoints use the averaged weights). Small DiTs are fast enough
that encoding the frames each step dominates: --latent-cache encodes every train sim once under all 8 --d4-shock
symmetries (exactly what sample_pairs would encode) and --sims-per-micro packs several sims into one micro-step.
With the cache: --history H trains [H, 1, s] (onestep.py: frames t - (H-1) s .. t -> t + s, frames before 0 = frame 0);
--strides S1 S2 .. trains one model on several strides with the stride as a conditioning scalar "dt" (Δt, not the
absolute time; validation at --stride); --pushforward-frac takes the unrolled steps' start frames from the cache.

    MAGI_DATASET=srba accelerate launch --multi_gpu --num_processes 4 -m magi_finetuning.train.train_onestep \\
        --stride 10 --vae-ckpt <single-frame vae_best> --ckpt-dir <scratch> --out <outputs> --steps N
"""
import argparse
import contextlib
import json
import os
import time
from pathlib import Path

import torch
import yaml
from accelerate.utils import DistributedDataParallelKwargs, set_seed
from torch.utils.data import DataLoader, Dataset, Subset

import magi_finetuning.compat as compat  # noqa: F401  (MAGI stand-ins first)
from magi_finetuning.data import Normalization, indices_of, load_split, stratified_subset
from magi_finetuning.datasets import SHOCK_SYMMETRIES, active, shock_direction, shock_transform
from magi_finetuning.dit import (SMALL_DITS, Model, build_dit, compile_layers, enable_gradient_checkpointing,
                                 scalar_embedding, set_fp32_matmul)
from magi_finetuning.onestep import (LATENT_TOKENS, chunk_scalars, onestep_loss, pair_kv_range, rollout,
                                     training_inputs)
from magi_finetuning.settings import FULL_FT, OUTPUTS
from magi_finetuning.train.train_full import (all_gpus_out_of_time, gradient_accumulation_for, load_resume_state,
                                              log_step, make_adamw8bit, make_scheduler, report_memory_and_speed,
                                              restore_random_state, restrict_attention_to_fused_kernels,
                                              save_full_checkpoint, save_resume_state)
from magi_finetuning.utils.resume import EpochShuffle, batches_from
from magi_finetuning.utils.runtime import JobTimer, check_adamw8bit, check_ckpt_dir, init_distributed, shutdown
from magi_finetuning.vae import load_vae

SCORE_FRAMES = list(range(10, 91, 10))
TIME_RANGE = (0.0, 1.0)  # the time scalar: frame index / 100


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stride", type=int, required=True, help="s of [1, 1, s]: frames between input and output")
    p.add_argument("--time-scalar", action="store_true", help="also condition on the given frame's index / 100")
    p.add_argument("--time-features", type=int, default=0,
                   help="T > 0 (with --time-scalar): T dedicated sin/cos frequencies for the frame scalar "
                        "(dit.NamedScalarEmbedding), periods 200 -> 2 frames")
    p.add_argument("--skip-starts", type=int, default=0,
                   help="N > 0: never start a pair at frames 1..N (SRBA frames 0-8 are the same field at rest, so "
                        "they would map one input to targets s..s+N); frame 0 -> frame s stays unambiguous")
    p.add_argument("--start0-frac", type=float, default=0.0,
                   help="f > 0: each pair starts at frame 0 with probability f (oversampling the rollout's first step)")
    p.add_argument("--vae-ckpt", required=True, help="single-frame VAE (train_vae.py --frames-per-sim)")
    p.add_argument("--pairs", type=int, default=16, help="pairs per sample (one sim), packed in one sequence")
    p.add_argument("--pushforward-frac", type=float, default=0.0,
                   help="pushforward training: this share of the pairs (with start >= depth x stride) get as context the "
                        "model's OWN prediction of their start frame, rolled out without gradient from the true frame "
                        "depth x stride earlier, so it learns to correct its own errors (0: true contexts only)")
    p.add_argument("--pushforward-depth", type=int, default=1,
                   help="max unrolled steps for --pushforward-frac (each micro-batch draws 1..this)")
    p.add_argument("--pushforward-sampler-steps", type=int, default=4, help="Euler steps of the unrolled steps")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--lora-rank", type=int, default=0, help="R > 0: LoRA adapters of rank R (0: full finetune)")
    p.add_argument("--lr", type=float, default=None, help="default: 1e-5 full, 1e-4 LoRA")
    p.add_argument("--lr-min", type=float, default=FULL_FT["eta_min"])
    p.add_argument("--warmup", type=int, default=100)
    p.add_argument("--shift", type=float, default=3.0, help="training t sampling (MAGI's sd3 shift)")
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--eval-sims", type=int, default=30)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--ckpt-dir", required=True)
    p.add_argument("--out", default=str(OUTPUTS / "onestep"))
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--tf32", action="store_true")
    p.add_argument("--mirror-y", action="store_true",
                   help="augment: half the samples mirrored in y (axis -1), velocityY negated. Valid for SRBA only: "
                        "planar shock along x, open boundaries, bubble centres symmetric about the mid line")
    p.add_argument("--init-from", default=None,
                   help="warm start: a full_*.safetensors of a run with the same conditioning (ignored on --resume)")
    p.add_argument("--emb-lr-mult", type=float, default=1.0,
                   help="learning rate of the conditioning embedding = this x --lr (full finetune)")
    p.add_argument("--d4-shock", action="store_true",
                   help="SRBA: each sample under one of the 8 symmetries of the square, velocity kept in the shock's "
                        "frame (shock_transform: channels never swapped), conditioned on the shock's travel "
                        "direction (shock_dx, shock_dy)")
    p.add_argument("--d4", action="store_true",
                   help="augment: each sample under one of the 8 symmetries of the square (x/y swap, flips, momenta "
                        "transformed, as the Euler D4 runs; eval.sampling_sweep.transform). Valid for Euler only")
    p.add_argument("--arch", default=None, choices=sorted(SMALL_DITS),
                   help="train this small DiT (dit.SMALL_DITS) from random init instead of finetuning the 4.5B")
    p.add_argument("--ema", type=float, default=0.0,
                   help="d > 0: exponential moving average of the weights, decay min(d, (1 + step) / (10 + step)); "
                        "validation, full_best and full_step checkpoints use the averaged weights")
    p.add_argument("--compile", action="store_true", help="dit.compile_layers (torch.compile of the layers' pieces)")
    p.add_argument("--latent-cache", default=None,
                   help="folder of every train sim's latents under the 8 --d4-shock symmetries (encoded by this run "
                        "where missing): training reads latents instead of encoding frames every step")
    p.add_argument("--sims-per-micro", type=int, default=1,
                   help="sims per micro-step (needs --latent-cache); the effective batch stays 32 sims")
    p.add_argument("--val-sampler-steps", type=int, default=4, help="sampler steps of the validation rollouts")
    p.add_argument("--history", type=int, default=1,
                   help="H > 1 (needs --latent-cache): [H, 1, s], the H frames t - (H-1) s, ..., t as context")
    p.add_argument("--strides", type=int, nargs="+", default=None,
                   help="Δt conditioning (needs --latent-cache): each pair's stride drawn from these, given to the model "
                        "as the scalar dt; --stride is the validation stride and must be one of them")
    args = p.parse_args()
    args.save_optimizer, args.no_save = False, False  # check_ckpt_dir / save helpers of train_full
    args.dataset = active().name
    if args.mirror_y and "velocityY" not in active().channels:
        raise ValueError("--mirror-y is SRBA's symmetry (velocityY)")
    if args.d4_shock and (active().name != "srba" or args.mirror_y or args.d4):
        raise ValueError("--d4-shock is SRBA's 8 symmetries (it includes --mirror-y; Euler: --d4)")
    if args.pushforward_frac > 0 and args.time_scalar:
        raise ValueError("--pushforward-frac: not with --time-scalar")
    if args.time_features and not args.time_scalar:
        raise ValueError("--time-features needs --time-scalar")
    if args.d4 and active().name != "euler":
        raise ValueError("--d4 is Euler's symmetry group (SRBA: --mirror-y only)")
    if args.latent_cache and (not args.d4_shock or args.time_scalar or args.skip_starts):
        raise ValueError("--latent-cache: the 8 --d4-shock symmetries, without --time-scalar / --skip-starts")
    if (args.history > 1 or args.strides) and not args.latent_cache:
        raise ValueError("--history / --strides need --latent-cache")
    if args.latent_cache and args.pushforward_frac > 0 and (args.history > 1 or args.strides):
        raise ValueError("--pushforward-frac with --latent-cache: one stride, --history 1")
    if args.strides and args.stride not in args.strides:
        raise ValueError(f"--stride {args.stride} (validation) must be one of --strides {args.strides}")
    if args.sims_per_micro > 1 and not args.latent_cache:
        raise ValueError("--sims-per-micro > 1 needs --latent-cache")
    if args.arch and args.lora_rank:
        raise ValueError("--arch trains every weight from scratch; no --lora-rank")
    if args.lr is None:
        args.lr = 1e-4 if args.lora_rank else 2e-4 if args.arch else FULL_FT["lr"]
    if args.warmup >= args.steps:
        raise ValueError("--warmup must be shorter than --steps")
    return args


def scalar_spec(args):
    """(names, ranges) of the conditioning embedding; recorded in args.yaml for loading the checkpoints."""
    spec = active()
    shock = ["shock_dx", "shock_dy"] if args.d4_shock else []
    strides = getattr(args, "strides", None)  # Δt: the stride (frames between context and target)
    names = list(spec.scalars) + shock + (["frame"] if args.time_scalar else []) + (["dt"] if strides else [])
    ranges = {**{k: list(v) for k, v in spec.scalar_ranges.items()}, **{k: [-1.0, 1.0] for k in shock},
              **({"frame": list(TIME_RANGE)} if args.time_scalar else {}),
              **({"dt": [0.0, float(max(strides))]} if strides else {})}
    return names, ranges


def run(args):
    timer = JobTimer()
    num_gpus = int(os.environ.get("WORLD_SIZE", "1"))
    grad_accum = gradient_accumulation_for(num_gpus * args.sims_per_micro)  # 32 sims per optimizer step
    accelerator = init_distributed(grad_accum, [DistributedDataParallelKwargs(gradient_as_bucket_view=True)])
    set_seed(FULL_FT["seed"], device_specific=True)
    restrict_attention_to_fused_kernels(accelerator)
    check_adamw8bit()
    spec = active()
    names, ranges = scalar_spec(args)

    # data: one sim per sample (the train split), frames normalized on the GPU with the VAE's normalization
    normalization = Normalization.of_vae_checkpoint(args.vae_ckpt)
    if normalization.channels != tuple(spec.channels):
        raise ValueError(f"{args.vae_ckpt} was trained on {normalization.channels}, not {spec.channels}")
    base = spec.reader(spec.train_h5, spec.num_frames)
    split = load_split()
    train_indices = indices_of(base, stratified_subset(split["train"], None))
    # with --latent-cache an item is the sim's row in the cache (no frames read); else the sim's frames
    train_set = SimRows(len(train_indices)) if args.latent_cache else Subset(base, train_indices)
    sampler = EpochShuffle(len(train_set), FULL_FT["seed"])
    loader = DataLoader(train_set, batch_size=args.sims_per_micro, sampler=sampler,
                        num_workers=0 if args.latent_cache else 4, drop_last=True)

    # model: released DiT (or with --arch a small one from random init), all weights trainable (fp32 master),
    # + the conditioning embedding
    dit, magi_config = build_dit(args.arch)
    if args.lora_rank:  # train_lora.build_lora_model: base frozen, fp32 adapters on the attention layers
        from peft import LoraConfig, inject_adapter_in_model

        from magi_finetuning.settings import LORA_TARGETS

        dit.requires_grad_(False)
        inject_adapter_in_model(LoraConfig(r=args.lora_rank, lora_alpha=args.lora_rank, target_modules=LORA_TARGETS), dit)
        for name, param in dit.named_parameters():
            if "lora_" in name:
                param.data = param.data.float()
                param.requires_grad_(True)
    else:
        dit = dit.float().requires_grad_(True)
    set_fp32_matmul(args.tf32)
    if args.arch is None:  # the 4.5B's activations don't fit otherwise; a small DiT's do
        enable_gradient_checkpointing(dit, None)
    if args.compile:
        compile_layers(dit)
    model = Model(dit, scalar_embedding(names, ranges, args.time_features,
                                        embedding_dim=magi_config.model_config.caption_channels))
    if args.init_from and not (args.resume and (Path(args.ckpt_dir) / "resume.pt").is_file()):
        # warm start from a full-finetune checkpoint of the same conditioning (DiT + embedding weights)
        from safetensors.torch import load_file

        state = load_file(args.init_from)
        missing, unexpected = model.load_state_dict(state, strict=False)
        params = {name for name, _ in model.named_parameters()}
        if unexpected or [m for m in missing if m in params]:
            raise ValueError(f"--init-from {args.init_from}: missing {[m for m in missing if m in params][:5]}, "
                             f"unexpected {unexpected[:5]}")
        accelerator.print(f"initialized from {args.init_from}")
    trainable = [p for p in model.parameters() if p.requires_grad]
    vae = load_vae(args.vae_ckpt)  # frozen, bf16 (encoder for training, decoder for validation)
    scale, clean_t = magi_config.runtime_config.scale_factor, magi_config.runtime_config.clean_t
    cache = cache_conditioning = None
    if args.latent_cache:
        cache = load_latent_cache(accelerator, args, spec, base, train_indices, vae, normalization)
        cache_conditioning = torch.tensor([spec.conditioning(base.ids[i]) for i in train_indices], device="cuda")

    out = Path(args.out)
    checkpoint_dir = Path(args.ckpt_dir)
    if accelerator.is_main_process:
        out.mkdir(parents=True, exist_ok=True)
        record = yaml.safe_dump({**vars(args), "scalar_names": names, "scalar_ranges": ranges,
                                 "channels": list(spec.channels), "grad_accum": grad_accum, "num_gpus": num_gpus,
                                 "full_ft_settings": {**FULL_FT, "betas": list(FULL_FT["betas"])}})
        (out / "args.yaml").write_text(record)
        n_saves = len(range(args.save_every, args.steps + 1, args.save_every)) + 2  # + best + last
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        check_ckpt_dir(args, sum(p.numel() for p in trainable), n_saves)
        (checkpoint_dir / "args.yaml").write_text(record)
    accelerator.print(f"{spec.name} [1, 1, {args.stride}], conditioning {names}, {len(train_set)} train sims, "
                      f"{args.pairs} pairs per sample, {args.steps} steps; {normalization.describe()}")
    val = load_val(spec, split, args, normalization) if accelerator.is_main_process else None

    params = trainable
    if args.emb_lr_mult != 1.0 and not args.lora_rank:  # the conditioning embedding at emb_lr_mult x the lr
        emb = {id(p) for p in model.scalar_emb.parameters()}
        params = [{"params": [p for p in trainable if id(p) not in emb]},
                  {"params": [p for p in trainable if id(p) in emb], "lr": args.lr * args.emb_lr_mult}]
    if args.lora_rank:
        optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.0)
    elif args.arch:  # from scratch: plain fp32 AdamW (the 8-bit states are for the 4.5B's memory)
        optimizer = torch.optim.AdamW(params, lr=args.lr, betas=FULL_FT["betas"], weight_decay=FULL_FT["weight_decay"],
                                      fused=True)
    else:
        optimizer = make_adamw8bit(params, args.lr)
    kind = f"LoRA rank {args.lora_rank}" if args.lora_rank else f"{args.arch} from scratch" if args.arch else "full"
    accelerator.print(f"trainable params: {sum(p.numel() for p in trainable):,} ({kind}), lr {args.lr:g}")
    scheduler = make_scheduler(optimizer, args)
    progress = {"step": 0, "micro_batches_done": 0, "world_size": None}
    best = {"val": float("inf"), "step": None}
    if args.resume and (checkpoint_dir / "resume.pt").is_file():
        progress = load_resume_state(checkpoint_dir, model, optimizer, scheduler, grad_accum)
        if (checkpoint_dir / "best.json").is_file():
            best = json.loads((checkpoint_dir / "best.json").read_text())
        if progress["step"] >= args.steps:
            accelerator.print(f"run already finished at step {progress['step']}; exiting")
            shutdown(accelerator)
            return
    step = progress["step"]
    ema = EMA(trainable, args.ema) if args.ema > 0 else None
    if ema is not None and step > 0:
        ema.load(checkpoint_dir / "ema.pt")
    averaged = ema.swapped_in if ema is not None else contextlib.nullcontext  # validate / save these weights
    model, optimizer, loader = accelerator.prepare(model, optimizer, loader)
    batches = batches_from(loader, accelerator, progress["micro_batches_done"], epoch_aware=[sampler])
    micro_batches_done = progress["micro_batches_done"]
    if step > 0:
        restore_random_state(accelerator, checkpoint_dir, progress["world_size"], step)
    if step == 0:
        with averaged():
            validate_and_keep(accelerator, model, vae, val, args, names, scale, clean_t, 0, best, checkpoint_dir)

    recent, steps_from = [], step
    timer.training_started()
    start_time = last = time.time()
    for batch in batches:
        micro_batches_done += 1
        if cache is not None:
            context, target, scalars, where = sample_cached_pairs(batch["row"], cache, cache_conditioning, scale, args)
            if args.pushforward_frac > 0:
                context = pushforward_cached(accelerator.unwrap_model(model), cache, where, context, scalars, scale,
                                             clean_t, args)
        else:
            context, target, scalars, x, starts = sample_pairs(batch, spec, normalization, vae, scale, args)
            if args.pushforward_frac > 0:
                context = pushforward_context(accelerator.unwrap_model(model), vae, x, starts, context, scalars, scale,
                                              clean_t, args)
        noisy, times, clean, noise = training_inputs(context, target, args.shift)
        with accelerator.accumulate(model):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                num_pairs = context.shape[0]  # --pairs x sims per micro-step
                velocity = model(noisy, times, chunk_scalars(scalars, args.history), (args.history + 1) * num_pairs,
                                 LATENT_TOKENS, pair_kv_range(num_pairs, history=args.history))
            loss = onestep_loss(velocity, clean, noise, args.history)
            accelerator.backward(loss)
            grad_norm = accelerator.clip_grad_norm_(trainable, FULL_FT["max_grad_norm"]) if accelerator.sync_gradients else None
            optimizer.step()
            optimizer.zero_grad(set_to_none=False)
        recent.append(loss.detach())
        if not accelerator.sync_gradients:
            continue
        lr = scheduler.get_last_lr()[0]
        scheduler.step()
        step += 1
        if ema is not None:
            ema.update(step)
        now = time.time()
        log_step(accelerator, step, recent, grad_norm, lr, now - last)
        recent, last = [], now
        if step % args.save_every == 0 or step == args.steps:
            if args.lora_rank:
                save_trained(accelerator, model, checkpoint_dir / f"lora_step{step:06d}.safetensors", True)
            else:
                with averaged():
                    save_full_checkpoint(accelerator, model, optimizer, checkpoint_dir, step, False)
        if step % args.eval_every == 0 or step == args.steps:
            with averaged():
                validate_and_keep(accelerator, model, vae, val, args, names, scale, clean_t, step, best, checkpoint_dir)
        if step >= args.steps:
            break
        if args.max_minutes is not None and all_gpus_out_of_time(start_time, args.max_minutes):
            accelerator.print(f"--max-minutes {args.max_minutes} reached after {step} steps; stopping")
            break

    save_resume_state(accelerator, model, optimizer, scheduler, step, micro_batches_done, checkpoint_dir)
    if ema is not None and accelerator.is_main_process:
        ema.save(checkpoint_dir / "ema.pt")
    report_memory_and_speed(accelerator, step - steps_from, start_time)
    if accelerator.is_main_process:
        timer.record(checkpoint_dir / "timing.json", "onestep", steps_from, step, num_gpus)
        if step >= args.steps:
            (checkpoint_dir / "finished.json").write_text(json.dumps({"steps": step, **best}))
    shutdown(accelerator)


@torch.no_grad()
def encode_frames_raw(vae, normalized, frames):
    """normalized (1, C, T, H, W); frames (K,) indices -> (K, 16, 1, h, w) unscaled latents in the encoder's dtype,
    each frame alone (what --latent-cache stores)."""
    from inference.model.vae import DiagonalGaussianDistribution

    picked = normalized[0][:, frames].transpose(0, 1)[:, :, None]  # (K, C, 1, H, W)
    clips = picked.expand(-1, -1, 4, -1, -1).bfloat16()  # each frame alone, repeated 4x (data.encode_image, batched)
    return DiagonalGaussianDistribution(vae.encoder(clips)).mode()[:, :, :1]


def encode_frames(vae, normalized, frames, scale):
    """normalized (1, C, T, H, W); frames (K,) indices -> (K, 16, 1, h, w) scaled latents, each frame alone."""
    return encode_frames_raw(vae, normalized, frames).float() * scale


def draw_starts(args, last_start: int, n: int) -> torch.Tensor:
    """n pair starts in 0..last_start (--skip-starts, --start0-frac), drawn on the GPU (exact resume)."""
    if args.skip_starts or args.start0_frac:
        allowed = torch.tensor([0] + list(range(args.skip_starts + 1, last_start + 1)), device="cuda")
        starts = allowed[torch.randint(0, len(allowed), (n,), device="cuda")]
        return torch.where(torch.rand(n, device="cuda") < args.start0_frac, 0, starts)
    return torch.randint(0, last_start + 1, (n,), device="cuda")  # as every earlier run (same random stream)


class SimRows(Dataset):
    """--latent-cache: item i is the i-th train sim's row in the cache."""

    def __init__(self, n: int):
        self.n = n

    def __len__(self):
        return self.n

    def __getitem__(self, index):
        return {"row": index}


def load_latent_cache(accelerator, args, spec, base, train_indices, vae, normalization) -> torch.Tensor:
    """(sims, 8, T, 16, h, w) on this GPU, in the encoder's dtype: every train sim's frames under the 8 SHOCK_SYMMETRIES,
    each frame encoded alone exactly as sample_pairs encodes it (shock_transform, normalization, encode_frames_raw).
    One file per sim (<cache>/<sim_id>.pt, (8, T, 16, h, w)); missing ones are encoded first, split over the GPUs.
    meta.json records the VAE and data, so a cache is never reused for another VAE."""
    folder = Path(args.latent_cache)
    meta = {"vae_ckpt": str(Path(args.vae_ckpt).resolve()), "data": str(spec.train_h5), "num_frames": spec.num_frames,
            "symmetries": [str(s) for s in SHOCK_SYMMETRIES], "channels": list(spec.channels)}
    if accelerator.is_main_process:
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / "meta.json").is_file():
            if json.loads((folder / "meta.json").read_text()) != meta:
                raise ValueError(f"--latent-cache {folder} was encoded for another VAE / data: {folder / 'meta.json'}")
        else:
            (folder / "meta.json").write_text(json.dumps(meta, indent=1))
    accelerator.wait_for_everyone()
    ids = [base.ids[i] for i in train_indices]
    todo = [i for k, i in enumerate(train_indices)
            if k % accelerator.num_processes == accelerator.process_index and not (folder / f"{base.ids[i]}.pt").is_file()]
    started = time.time()
    velocity_y = spec.channels.index("velocityY")
    for i in todo:
        sample = base[i]
        fields = torch.stack([sample[c] for c in spec.channels])[None].cuda().float()  # (1, C, T, H, W)
        frames = torch.arange(fields.shape[2], device="cuda")
        per_symmetry = []
        for symmetry in SHOCK_SYMMETRIES:
            x = normalization.apply(shock_transform(fields, symmetry, velocity_y))
            per_symmetry.append(torch.cat([encode_frames_raw(vae, x, part)[:, :, 0] for part in frames.split(32)]))
        tmp = folder / f"{base.ids[i]}.pt.tmp{accelerator.process_index}"
        torch.save(torch.stack(per_symmetry).cpu(), tmp)  # (8, T, 16, h, w)
        tmp.rename(folder / f"{base.ids[i]}.pt")
    if todo:
        print(f"GPU {accelerator.process_index}: encoded {len(todo)} sims x 8 symmetries in {time.time() - started:.0f} s",
              flush=True)
    accelerator.wait_for_everyone()
    cache = torch.stack([torch.load(folder / f"{sim_id}.pt", map_location="cpu") for sim_id in ids]).cuda()
    accelerator.print(f"latent cache {folder}: {tuple(cache.shape)} {cache.dtype}, {cache.numel() * cache.element_size() / 1e9:.1f} GB per GPU")
    return cache


SHOCK_DIRECTIONS = torch.tensor([shock_direction(s) for s in SHOCK_SYMMETRIES])  # (8, 2), SHOCK_SYMMETRIES order


def sample_cached_pairs(rows, cache, conditioning, scale, args):
    """A micro-step's sims (rows of the latent cache) -> --pairs groups each, as sample_pairs: each sim under one of the
    8 symmetries; per pair a stride (--strides, else --stride) and a start t uniform in 0..T-1-stride (frame 0 with
    probability --start0-frac); context = frames t - (H-1) stride, ..., t (clamped at frame 0), target t + stride.
    All draws on the GPU. Returns (context (P, 16, H, h, w), target (P, 16, 1, h, w), scalars (P, n),
    where = (rows, symmetries, starts, strides) per pair)."""
    n = len(rows) * args.pairs
    rows = rows.to(cache.device).repeat_interleave(args.pairs)
    symmetry = torch.randint(0, len(SHOCK_SYMMETRIES), (len(rows) // args.pairs,), device="cuda")
    symmetry = symmetry.repeat_interleave(args.pairs)
    if args.strides:
        options = torch.tensor(args.strides, device="cuda")
        strides = options[torch.randint(0, len(options), (n,), device="cuda")]
    else:
        strides = torch.full((n,), args.stride, device="cuda")
    last_start = cache.shape[2] - 1 - strides
    starts = (torch.rand(n, device="cuda") * (last_start + 1)).long().clamp(max=last_start)
    starts = torch.where(torch.rand(n, device="cuda") < args.start0_frac, 0, starts)
    back = torch.arange(args.history - 1, -1, -1, device="cuda")  # oldest first
    frames = (starts[:, None] - strides[:, None] * back).clamp(min=0)  # (P, H)
    context = cache[rows[:, None], symmetry[:, None], frames]  # (P, H, 16, h, w)
    target = cache[rows, symmetry, starts + strides][:, None]  # (P, 1, 16, h, w)
    scaled = lambda z: z.transpose(1, 2).float() * scale  # -> (P, 16, H, h, w)
    scalars = [conditioning[rows], SHOCK_DIRECTIONS.to(cache.device)[symmetry]]
    if args.strides:
        scalars.append(strides[:, None].float())
    return scaled(context), scaled(target), torch.cat(scalars, dim=1).float(), (rows, symmetry, starts, strides)


def pushforward_cached(model, cache, where, context, scalars, scale, clean_t, args):
    """pushforward_context with the unrolled steps' start frames from the latent cache (one stride, history 1). The
    rollout batch is padded to a multiple of 16 pairs (repeating picked ones) so torch.compile sees few shapes."""
    from magi_finetuning.onestep import rollout

    rows, symmetry, starts, _ = where
    depth = int(torch.randint(1, args.pushforward_depth + 1, (), device="cuda"))
    use = (torch.rand(len(starts), device="cuda") < args.pushforward_frac) & (starts >= depth * args.stride)
    picked = use.nonzero()[:, 0]
    m = len(picked)
    if m == 0:
        return context
    padded = picked[torch.arange(min(-(-m // 16) * 16, len(starts)), device="cuda") % m]
    earlier = cache[rows[padded], symmetry[padded], starts[padded] - depth * args.stride][:, :, None].float() * scale
    with torch.no_grad():
        own = rollout(model, earlier, scalars[padded], depth, args.stride, num_steps=args.pushforward_sampler_steps,
                      shift=5.0, clean_t=clean_t)  # (m', 16, depth, h, w)
    context = context.clone()
    context[picked] = own[:m, :, -1:].to(context.dtype)
    return context


class EMA:
    """Exponential moving average of the trainable weights, fp32, kept on every GPU (DDP keeps the weights identical,
    so the averages are too). Decay min(decay, (1 + step) / (10 + step)): short memory while the weights move fast."""

    def __init__(self, params, decay: float):
        self.params, self.decay = list(params), decay
        self.shadow = [p.detach().float().clone() for p in self.params]

    @torch.no_grad()
    def update(self, step: int) -> None:
        decay = min(self.decay, (1 + step) / (10 + step))
        torch._foreach_lerp_(self.shadow, [p.detach().float() for p in self.params], 1 - decay)

    @contextlib.contextmanager
    def swapped_in(self):
        """The averaged weights in the model inside the block (validation, saving), the trained ones after."""
        trained = [p.detach().clone() for p in self.params]
        with torch.no_grad():
            torch._foreach_copy_(self.params, self.shadow)
        try:
            yield
        finally:
            with torch.no_grad():
                torch._foreach_copy_(self.params, trained)

    def save(self, path: Path) -> None:
        torch.save([s.cpu() for s in self.shadow], path)

    def load(self, path: Path) -> None:
        saved = torch.load(path, map_location="cuda")
        if len(saved) != len(self.shadow):
            raise RuntimeError(f"{path}: {len(saved)} tensors, the model has {len(self.shadow)}")
        self.shadow = [s.float() for s in saved]


def sample_pairs(batch, spec, normalization, vae, scale, args):
    """One sim -> P random pairs: (context (P, 16, 1, h, w), target (P, ...), scalars (P, n))."""
    fields = torch.stack([batch[c] for c in spec.channels], dim=1).cuda().float()  # (1, C, T, H, W)
    if args.mirror_y and torch.rand((), device="cuda") < 0.5:  # drawn on the GPU: exact resume
        fields = fields.flip(-1)
        fields[:, spec.channels.index("velocityY")] *= -1
    if args.d4:  # one of the 8, drawn on the GPU: exact resume
        from magi_finetuning.eval.sampling_sweep import SYMMETRIES, transform
        fields = transform(fields, SYMMETRIES[int(torch.randint(0, 8, (), device="cuda"))])
    direction = []
    if args.d4_shock:  # one of the 8, drawn on the GPU: exact resume
        symmetry = SHOCK_SYMMETRIES[int(torch.randint(0, 8, (), device="cuda"))]
        fields = shock_transform(fields, symmetry, spec.channels.index("velocityY"))
        direction = shock_direction(symmetry)
    x = normalization.apply(fields)
    starts = draw_starts(args, x.shape[2] - 1 - args.stride, args.pairs)
    frames, inverse = torch.unique(torch.cat([starts, starts + args.stride]), return_inverse=True)
    latents = encode_frames(vae, x, frames, scale)
    context, target = latents[inverse[:args.pairs]], latents[inverse[args.pairs:]]
    scalars = torch.tensor([spec.conditioning(batch["id"][0]) + direction], device="cuda").expand(args.pairs, -1)
    if args.time_scalar:
        scalars = torch.cat([scalars, starts[:, None].float() / 100.0], dim=1)
    return context, target, scalars, x, starts


def pushforward_context(model, vae, x, starts, context, scalars, scale, clean_t, args):
    """Pushforward (Brandstetter et al. 2022): replace the true context of a random --pushforward-frac of the pairs by
    the model's own prediction of that frame, rolled out (no gradient, --pushforward-sampler-steps Euler steps per
    step) over `depth` steps from the true frame depth x stride earlier; depth drawn in 1..--pushforward-depth per
    micro-batch. Pairs starting before depth x stride keep their true context. All draws on the GPU (exact resume)."""
    from magi_finetuning.onestep import rollout

    depth = int(torch.randint(1, args.pushforward_depth + 1, (), device="cuda"))
    use = (torch.rand(len(starts), device="cuda") < args.pushforward_frac) & (starts >= depth * args.stride)
    picked = use.nonzero()[:, 0]
    if len(picked) == 0:
        return context
    earlier = encode_frames(vae, x, (starts[picked] - depth * args.stride).tolist(), scale)  # (m, 16, 1, h, w)
    with torch.no_grad():
        own = rollout(model, earlier, scalars[picked], depth, args.stride, num_steps=args.pushforward_sampler_steps,
                      shift=5.0, clean_t=clean_t)  # (m, 16, depth, h, w)
    context = context.clone()
    context[picked] = own[:, :, -1:].to(context.dtype)
    return context


def load_val(spec, split, args, normalization):
    """GPU 0: the val sims' frame 0 and scored frames (normalized), and their conditioning."""
    base = spec.reader(spec.train_h5, spec.num_frames)
    ids = stratified_subset(split["val"], args.eval_sims)
    keep = [0] + SCORE_FRAMES
    frames, scalars = [], []
    for sim_id in ids:
        sample = base[base.ids.index(sim_id)]
        fields = torch.stack([sample[c][keep] for c in spec.channels])[None].cuda().float()
        frames.append(normalization.apply(fields))
        scalars.append(spec.conditioning(sim_id) + ([1.0, 0.0] if args.d4_shock else [])  # val: shock along +x
                       + ([float(args.stride)] if args.strides else []))  # Δt: the validation stride
    return {"frames": torch.cat(frames), "scalars": torch.tensor(scalars, device="cuda"), "ids": ids}


@torch.no_grad()
def validate(model, vae, val, args, scale, clean_t) -> list[float]:
    """Rollouts of all val sims from frame 0 (one packed sequence), VRMSE per field on the scored frames. The module
    mode is left alone: MAGI's DiT in train mode swaps the conditioning for its 800-token null caption (CFG
    dropout), which the Euler trainers also never enable."""
    from magi_finetuning.eval.report import vrmse

    start = torch.cat([encode_frames(vae, f[None], [0], scale) for f in val["frames"]])
    steps_ahead = max(SCORE_FRAMES) // args.stride
    latents = rollout(model, start, val["scalars"], steps_ahead, args.stride, num_steps=args.val_sampler_steps, shift=5.0,
                      clean_t=clean_t,
                      time_scalar=args.time_scalar, history=args.history)  # (N, 16, K, h, w): frames s, 2 s, ...
    wanted = [k // args.stride - 1 for k in SCORE_FRAMES]
    per_sim = []
    for i in range(latents.shape[0]):
        z = (latents[i, :, wanted] / scale).transpose(0, 1)[:, :, None]  # (9, 16, 1, h, w), one latent each
        decoded = vae.decoder(z.bfloat16())[:, :, 0].transpose(0, 1)[None]  # first of the 4 frames -> (1, C, 9, H, W)
        truth = val["frames"][i:i + 1, :, 1:]
        per_sim.append(vrmse(decoded.float().clamp(-1, 1), truth.clamp(-1, 1)))
    return torch.tensor(per_sim).mean(dim=0).tolist()


def validate_and_keep(accelerator, model, vae, val, args, names, scale, clean_t, step, best, checkpoint_dir):
    """GPU 0 validates (the others wait); a new best is saved as full_best.safetensors."""
    result = torch.zeros(1, device="cuda")
    if accelerator.is_main_process:
        started = time.time()
        per_field = validate(accelerator.unwrap_model(model), vae, val, args, scale, clean_t)
        result[0] = sum(per_field) / len(per_field)
        accelerator.print(f"[eval] step {step}  val rollout VRMSE (frames 10..90) "
                          + "  ".join(f"{c} {v:.4f}" for c, v in zip(active().channels, per_field))
                          + f"  mean {result.item():.4f}  ({time.time() - started:.0f} s)")
        with open(Path(args.out) / "val_history.jsonl", "a") as history:
            history.write(json.dumps({"step": step, **dict(zip(active().channels, per_field)), "mean": result.item()}) + "\n")
    torch.distributed.broadcast(result, src=0)
    if step > 0 and result.item() < best["val"]:
        best.update(val=result.item(), step=step)
        name = "lora_best.safetensors" if args.lora_rank else "full_best.safetensors"
        save_trained(accelerator, model, checkpoint_dir / name, bool(args.lora_rank))
        if accelerator.is_main_process:
            (checkpoint_dir / "best.json").write_text(json.dumps(best))
            accelerator.print(f"new best val {result.item():.4f} at step {step}: {name}")
    accelerator.wait_for_everyone()


def save_trained(accelerator, model, path: Path, lora: bool) -> None:
    """GPU 0: LoRA: the trained weights only (adapters + conditioning embedding, fp32, as train_lora); full: every
    weight in bf16 (as train_full). dit.load_trained_dit tells them apart by the lora_ keys."""
    if not accelerator.is_main_process:
        return
    from safetensors.torch import save_file

    unwrapped = accelerator.unwrap_model(model)
    if lora:
        weights = {n: p.detach().float().cpu().contiguous() for n, p in unwrapped.named_parameters() if p.requires_grad}
    else:
        weights = {n: p.detach().to(torch.bfloat16).cpu().contiguous() for n, p in unwrapped.named_parameters()}
    save_file(weights, str(path))
    accelerator.print(f"saved {path.name}")


if __name__ == "__main__":
    run(parse_args())
