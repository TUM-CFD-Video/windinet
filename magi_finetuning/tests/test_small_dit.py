"""Small MAGI-1 DiT from scratch (dit.SMALL_DITS) for the SRBA one-step model [1, 1, 10]: parameter count, init,
does it learn, and how fast it trains. One GPU, ~10 min; decides the from-scratch recipe's micro-batch, the
tf32 / compile flags, and whether training needs a latent cache (with a 4.5B DiT the VAE encoder's share of a
step was small; with a ~40x smaller DiT it may dominate).

    MAGI_DATASET=srba sbatch jobs/jupiter/magi1/quick_test.sbatch -m magi_finetuning.tests.test_small_dit \\
        [--arch s12x768] [--vae-ckpt <single-frame D4 VAE>]

Checks, on one train sim of the real data (D4 VAE, the 93-frame data, Mach / bubbles / shock direction):
  - parameter count; every weight finite; at init the predicted velocity is exactly 0 (zero final linear)
  - it learns: 150 AdamW steps on 16 fixed pairs cut the loss by over 30%
  - compat's grouped attention (equal-shape chunks in one SDPA call) gives the per-chunk loop's loss and gradients
    (relative gradient difference against the loop's own run-to-run noise), and is faster
  - compile_layers gives eager's loss and gradients, on the same weights and input
  - speed of one training micro-step as train_onestep (bf16 autocast, fp32 weights, onestep_loss, fused AdamW) on
    P packed pairs: median time, peak memory, and the seconds per optimizer step of 512 pairs (effective batch
    32 sims x 16 pairs) on 4 GPUs
  - VAE encoder: seconds per frame as train_onestep.encode_frames (32 frames, one sim's 16 pairs)
  - validation rollout: 30 sims x 9 steps x 4 Euler steps
"""
import argparse
import statistics
import time
from types import SimpleNamespace

import torch
from torch.utils.data import DataLoader, Subset

import magi_finetuning.compat as compat  # (stand-ins before MAGI imports; grouped_attention switch)
from magi_finetuning.data import Normalization
from magi_finetuning.datasets import active
from magi_finetuning.dit import Model, build_dit, compile_layers, scalar_embedding, set_fp32_matmul
from magi_finetuning.onestep import LATENT_TOKENS, chunk_scalars, onestep_loss, pair_kv_range, rollout, training_inputs
from magi_finetuning.settings import SCRATCH
from magi_finetuning.train.train_onestep import encode_frames, sample_pairs, scalar_spec
from magi_finetuning.utils.runtime import init_magi_parallel_state
from magi_finetuning.vae import load_vae

RESULTS = []
PAIRS_PER_STEP, GPUS = 512, 4  # effective batch of the 4.5B runs: 32 sims x 16 pairs, on 4 GPUs
WARMUP, TIMED = 3, 10


def check(name: str, ok: bool, detail: str = "") -> None:
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}", flush=True)


def synced_time(fn, repeats: int) -> list[float]:
    times = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - start)
    return times


def micro_step(model, optimizer, context, target, scalars, shift=3.0):
    """One training micro-step of train_onestep (no gradient accumulation): loss, backward, AdamW step."""
    noisy, times, clean, noise = training_inputs(context, target, shift)
    pairs = context.shape[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        velocity = model(noisy, times, chunk_scalars(scalars), 2 * pairs, LATENT_TOKENS, pair_kv_range(pairs))
    loss = onestep_loss(velocity, clean, noise)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    optimizer.zero_grad(set_to_none=False)
    return loss.detach()


def loss_and_grads(model, context, target, scalars, shift=3.0):
    """Loss and every 16th gradient entry of a training micro-step (same t / noise each call: seeded), no update."""
    model.zero_grad(set_to_none=True)
    torch.manual_seed(1)
    noisy, times, clean, noise = training_inputs(context, target, shift)
    pairs = context.shape[0]
    with torch.autocast("cuda", dtype=torch.bfloat16):
        velocity = model(noisy, times, chunk_scalars(scalars), 2 * pairs, LATENT_TOKENS, pair_kv_range(pairs))
    loss = onestep_loss(velocity, clean, noise)
    loss.backward()
    grads = torch.cat([p.grad.flatten()[::16].float() for p in model.parameters() if p.grad is not None])
    model.zero_grad(set_to_none=True)
    return loss.item(), grads


def rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a - b).norm() / b.norm()).item()


def tile(t: torch.Tensor, n: int) -> torch.Tensor:
    return t.repeat(-(-n // t.shape[0]), *[1] * (t.dim() - 1))[:n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--arch", default="s12x768")
    p.add_argument("--vae-ckpt", default=str(SCRATCH / "magi1_vae_srba_frames_d4" / "vae_best.safetensors"))
    args = p.parse_args()
    torch.cuda.set_device(0)
    init_magi_parallel_state()
    compat.restrict_sdpa_backends()
    spec = active()
    print(f"dataset {spec.name}, arch {args.arch}, VAE {args.vae_ckpt}", flush=True)

    # real pairs: 16 from one train sim, as train_onestep.sample_pairs (D4 orientation, Mach / bubbles / direction)
    run = SimpleNamespace(d4_shock=True, time_scalar=False, mirror_y=False, d4=False, stride=10, pairs=16,
                          skip_starts=0, start0_frac=0.3)
    names, ranges = scalar_spec(run)
    normalization = Normalization.of_vae_checkpoint(args.vae_ckpt)
    vae = load_vae(args.vae_ckpt)
    scale = 0.18215  # MAGI-1 runtime_config.scale_factor
    batch = next(iter(DataLoader(Subset(spec.reader(spec.train_h5, spec.num_frames), [0]), batch_size=1)))
    context, target, scalars, x, _ = sample_pairs(batch, spec, normalization, vae, scale, run)
    print(f"conditioning {names}: {scalars[0].tolist()}; latents {tuple(context.shape)}, std {context.std():.3f}")

    # VAE encoder, as every training micro-step (one sim: up to 32 distinct frames)
    frames = torch.arange(0, 32, device="cuda")
    enc = synced_time(lambda: encode_frames(vae, x, frames, scale), 1 + 5)[1:]
    enc_frame = statistics.median(enc) / 32
    print(f"VAE encode: {enc_frame * 1e3:.1f} ms per frame; 32 frames {statistics.median(enc):.3f} s", flush=True)

    # model from scratch
    dit, cfg = build_dit(args.arch)
    model = Model(dit, scalar_embedding(names, ranges, embedding_dim=cfg.model_config.caption_channels))
    model.requires_grad_(True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"parameters: DiT {sum(p.numel() for p in dit.parameters()) / 1e6:.1f} M, with embedding "
          f"{n_params / 1e6:.1f} M; config {cfg.model_config.num_layers} layers x {cfg.model_config.hidden_size}, "
          f"{cfg.model_config.num_attention_heads} heads x {cfg.model_config.kv_channels}", flush=True)
    check("all weights finite", all(torch.isfinite(p).all() for p in model.parameters()))
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        noisy, times, _, _ = training_inputs(context, target, 3.0)
        v0 = model(noisy, times, chunk_scalars(scalars), 32, LATENT_TOKENS, pair_kv_range(16))
    check("velocity is 0 at init (zero final linear)", bool((v0 == 0).all()), f"max |v| {v0.abs().max():.2e}")

    # it learns: fixed 16 pairs, fixed noise draws re-sampled each step (as training)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01, fused=True)
    torch.manual_seed(0)
    losses = [micro_step(model, optimizer, context, target, scalars).item() for _ in range(150)]
    first, last = statistics.mean(losses[:10]), statistics.mean(losses[-10:])
    check("learns: 150 steps on 16 fixed pairs cut the loss by over 30%", last < 0.7 * first,
          f"loss {first:.4f} -> {last:.4f} (mean of first / last 10)")

    # grouped attention vs MAGI's per-chunk loop (compat.grouped_attention), same weights and input
    c16, t16, s16 = context, target, scalars
    compat.grouped_attention = False
    loss_loop, grad_loop = loss_and_grads(model, c16, t16, s16)
    _, grad_loop2 = loss_and_grads(model, c16, t16, s16)
    compat.grouped_attention = True
    loss_grouped, grad_grouped = loss_and_grads(model, c16, t16, s16)
    floor = rel(grad_loop2, grad_loop)
    diff = rel(grad_grouped, grad_loop)
    check("grouped attention = per-chunk loop", abs(loss_grouped - loss_loop) <= 1e-3 * abs(loss_loop) + 1e-6
          and diff <= max(5 * floor, 2e-2),
          f"loss {loss_loop:.6f} vs {loss_grouped:.6f}; grad rel diff {diff:.2e} (loop vs itself {floor:.2e})")

    rows = {}

    def timed(label, pairs):
        c, t, s_ = tile(context, pairs), tile(target, pairs), tile(scalars, pairs)
        torch.cuda.reset_peak_memory_stats()
        try:
            micro_step(model, optimizer, c, t, s_)  # (+ compile) before timing
            times = synced_time(lambda: micro_step(model, optimizer, c, t, s_), WARMUP + TIMED)[WARMUP:]
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"{label:24s} P={pairs:3d}: out of memory", flush=True)
            return
        step = statistics.median(times)
        per_opt_step = step * PAIRS_PER_STEP / (pairs * GPUS)  # DiT only, 4 GPUs share the 512 pairs
        rows[(label, pairs)] = (step, per_opt_step, torch.cuda.max_memory_allocated() / 1e9)
        print(f"{label:24s} P={pairs:3d}: {step * 1e3:7.1f} ms per micro-step, {pairs / step:7.0f} pairs/s, "
              f"DiT {per_opt_step:.3f} s per optimizer step (512 pairs, 4 GPUs), peak {rows[(label, pairs)][2]:.1f} GB",
              flush=True)

    set_fp32_matmul(True)
    compat.grouped_attention = False
    timed("tf32, per-chunk loop", 16)
    compat.grouped_attention = True
    for pairs in (16, 64, 128):
        timed("tf32, grouped", pairs)

    # compile: same weights and input as eager
    loss_eager, grad_eager = loss_and_grads(model, c16, t16, s16)
    _, grad_eager2 = loss_and_grads(model, c16, t16, s16)
    compile_layers(dit)
    loss_compiled, grad_compiled = loss_and_grads(model, c16, t16, s16)
    floor = rel(grad_eager2, grad_eager)
    diff = rel(grad_compiled, grad_eager)
    check("compiled = eager", abs(loss_compiled - loss_eager) <= 1e-2 * abs(loss_eager) and diff <= max(5 * floor, 5e-2),
          f"loss {loss_eager:.6f} vs {loss_compiled:.6f}; grad rel diff {diff:.2e} (eager vs itself {floor:.2e})")
    for pairs in (64, 128):
        timed("tf32 + compile, grouped", pairs)

    # encoder share of a step if latents are encoded on the fly: each GPU encodes its 8 sims x 32 frames
    best = min((v for v in rows.values() if v), key=lambda v: v[1])
    encode_per_step = 8 * 32 * enc_frame
    print(f"\nper optimizer step (512 pairs on 4 GPUs): DiT {best[1]:.3f} s (best variant), "
          f"VAE encode on the fly {encode_per_step:.3f} s per GPU -> encoder share "
          f"{encode_per_step / (encode_per_step + best[1]):.0%}", flush=True)

    # validation rollout: 30 sims x 9 steps (frame 0 -> 90), 4 Euler steps each
    model.eval()
    starts, conds = tile(context, 30), tile(scalars, 30)
    roll = synced_time(lambda: rollout(model, starts, conds, 9, 10, num_steps=4), 1 + 2)[1:]
    print(f"rollout 30 sims x 9 steps: {statistics.median(roll):.2f} s", flush=True)

    print(f"\n{sum(RESULTS)}/{len(RESULTS)} checks passed")
    if not all(RESULTS):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
