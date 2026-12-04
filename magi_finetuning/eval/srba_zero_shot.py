"""The Euler-trained MAGI-1 on 2D_SRBA_OOOO without any training ("zero shot"), 2026-11-18.

SRBA is written in Euler's variables and units (srba_transfer_check: density / rho_ref, momentum rho u /
(rho_ref u_ref), pressure / (rho_ref u_ref^2), transposed to Euler's (x, y) layout), with u_ref = 811 m/s so that
SRBA moves as many pixels per frame as Euler does, normalized with the F3 VAE's (Euler) normalization and
conditioned on gamma = 1.4 (air; the R22 bubbles have 1.249, which the model cannot be told).

Per test sim and start frame s (0, 10, 20): frame s is given, frames s+1..100 are generated (100 - s frames; the
sampler of the checkpoint curves: 4 Euler steps per chunk, shift 5, seed 42 + sim index) and scored like
evaluate.benchmark on frames s+10, s+20, ... <= 100 (k steps after the given frame, normalized space, clamped).
Also per sim: the VAE round trip of frames 1..100 and "copy frame s" (nothing moves), the baseline to beat.
Frame 0 holds no shock (it enters through the left edge around frame 8-10, set by the Mach number, which the
model is not given), so from frame 0 the model can at best keep the bubbles still; from 10 and 20 the shock is in.

    python -m magi_finetuning.eval.srba_zero_shot --out <dir> --shard i --num-shards n [--video-sims ...]
    python -m magi_finetuning.eval.srba_zero_shot --out <dir> --report-only
    python -m magi_finetuning.eval.srba_zero_shot --make-video-stats <json>      (CPU, once)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from magi_finetuning.datasets import DATASETS, srba_bubbles, srba_mach
from magi_finetuning.eval.srba_transfer_check import srba_as_euler
from magi_finetuning.settings import OUTPUTS, SAMPLER_WINDOW, SCRATCH

RHO_REF, U_REF = 1.2041, 811.19  # srba_transfer_check, summary.json of 2026-11-18 (air at rest; box fits of the pace)
GAMMA = 1.4
STARTS = (0, 10, 20)
DIT = SCRATCH / "magi1_dit_full_24000_plus6000_lr2e-6_d4aug_on_F3" / "full_step006000.safetensors"
VIDEO_STATS = OUTPUTS / "srba" / "srba_as_euler_video_stats.json"
EULER_NAMES = ("density", "momentum_x", "momentum_y", "pressure")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dit-ckpt", default=str(DIT))
    p.add_argument("--vae-ckpt", default=None, help="default: VAE F3")
    p.add_argument("--num-steps", type=int, default=4)
    p.add_argument("--shift", type=float, default=5.0)
    p.add_argument("--window", type=int, default=SAMPLER_WINDOW)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--video-sims", nargs="*", default=[], metavar="NAME=SIM_ID")
    p.add_argument("--video-starts", type=int, nargs="*", default=[0, 20])
    p.add_argument("--video-stats", default=str(VIDEO_STATS))
    p.add_argument("--video-slowdown", type=float, default=8.0)
    p.add_argument("--max-minutes", type=float, default=None)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--make-video-stats", default=None, metavar="JSON")
    p.add_argument("--out", default=None)
    return p.parse_args()


def scored(prediction, truth, ssim_fn, frames):
    """prediction: frames 1..F after the given one; truth: the given frame + frames 1..F (normalized)."""
    from magi_finetuning.eval.report import benchmark_metrics, vrmse

    index = torch.tensor(frames, device=truth.device)
    result = benchmark_metrics(prediction.index_select(2, index - 1).clamp(-1, 1),
                               truth.index_select(2, index).clamp(-1, 1), ssim_fn)
    result["all_frames"] = sum(vrmse(prediction, truth[:, :, 1:])) / prediction.shape[1]
    return result


def score_shard(args, out: Path) -> None:
    from torch.utils.data import DataLoader, Subset

    from magi_finetuning.data import Normalization, build_latent_sequence, encode_image
    from magi_finetuning.dit import load_trained_dit, rollout
    from magi_finetuning.eval.evaluate import SEED, decode_body, make_case_figures
    from magi_finetuning.eval.latent_sensitivity import VAES
    from magi_finetuning.settings import CHUNK_WIDTH
    from magi_finetuning.utils.runtime import init_magi_parallel_state
    from magi_finetuning.vae import load_vae
    from windinet.losses import SSIMLoss

    started = time.time()
    srba = DATASETS["srba"]
    dataset = srba.reader(srba.test_h5, 101)
    videos = {entry.split("=")[-1]: entry.split("=")[0] for entry in args.video_sims}
    unknown = set(videos) - set(dataset.ids)
    if unknown:
        raise ValueError(f"--video-sims not in test.h5: {sorted(unknown)}")
    order = sorted(range(len(dataset)), key=lambda i: dataset.ids[i] not in videos)  # video sims first
    mine = order[args.shard::args.num_shards]
    if videos:
        (out / "videos").mkdir(exist_ok=True)

    vae_ckpt = args.vae_ckpt or str(VAES["F3"])
    torch.cuda.set_device(0)
    init_magi_parallel_state()
    vae = load_vae(vae_ckpt)
    normalization = Normalization.of_vae_checkpoint(vae_ckpt)
    model, magi_config, is_full_finetune = load_trained_dit(args.dit_ckpt)
    scale, clean_t = magi_config.runtime_config.scale_factor, magi_config.runtime_config.clean_t
    ssim_fn = SSIMLoss(channels=4).cuda()
    sampler = dict(num_steps=args.num_steps, shift=args.shift, clean_t=clean_t, window=args.window,
                   use_autocast=is_full_finetune)
    gamma = torch.tensor([[GAMMA]], device="cuda")
    settings = {"dit_ckpt": args.dit_ckpt, "vae_ckpt": vae_ckpt, "num_steps": args.num_steps, "shift": args.shift,
                "window": args.window, "rho_ref": RHO_REF, "u_ref": U_REF, "gamma": GAMMA, "starts": list(STARTS)}
    score_file = out / f"scores_shard{args.shard}.json"
    rows = []
    if score_file.is_file():
        earlier = json.loads(score_file.read_text())
        if earlier["settings"] != settings:
            raise ValueError(f"{score_file} holds scores of other settings")
        rows = earlier["rows"]
    done = {row["sim_id"] for row in rows}
    print(f"loaded after {time.time() - started:.0f} s; {len(mine)} sims, {len(done)} done", flush=True)

    loader = DataLoader(Subset(dataset, [i for i in mine if dataset.ids[i] not in done]), batch_size=None,
                        num_workers=4)  # the gzip reads overlap the GPU work
    for count, sample in enumerate(loader, 1):
        if args.max_minutes and time.time() - started > 60 * args.max_minutes:
            print(f"stopped: --max-minutes {args.max_minutes}", flush=True)
            break
        sim_started = time.time()
        sim_id = sample["id"]
        index = dataset.ids.index(sim_id)
        physical = srba_as_euler(sample, RHO_REF, U_REF)[None].cuda()  # (1, 4, 101, X, Y), Euler's variables
        truth_all = normalization.apply(physical)
        scores = {}
        latents, num_body = build_latent_sequence(vae.encoder, truth_all, scale)
        roundtrip = decode_body(vae, latents / scale, num_body, 100)
        scores["roundtrip"] = scored(roundtrip, truth_all, ssim_fn, list(range(10, 91, 10)))
        for start in STARTS:
            truth = truth_all[:, :, start:]
            num_frames = truth.shape[2] - 1
            frames = [k for k in range(10, 91, 10) if k <= num_frames]
            image_latent = encode_image(vae.encoder, truth[:, :, :1]) * scale
            # the layout of build_latent_sequence: image + body latents of the frames padded to 16, in whole chunks
            num_body = num_frames // 4
            num_chunks = -(-(1 + (num_frames + (-num_frames % 16)) // 4) // CHUNK_WIDTH)
            tokens_per_chunk = CHUNK_WIDTH * (image_latent.shape[3] // 2) * (image_latent.shape[4] // 2)
            torch.manual_seed(SEED + index)
            generated = rollout(model, image_latent, gamma, num_chunks, tokens_per_chunk, **sampler)
            prediction = decode_body(vae, generated / scale, num_body, num_frames)
            scores[f"from{start}"] = scored(prediction, truth, ssim_fn, frames)
            scores[f"copy{start}"] = scored(truth[:, :, :1].expand(-1, -1, num_frames, -1, -1), truth, ssim_fn, frames)
            if sim_id in videos and start in args.video_starts:
                make_case_figures(normalization.invert(prediction), physical[:, :, start:],
                                  f"{videos[sim_id]}_from_frame{start}",
                                  f"MAGI-1 Euler model, no SRBA training, from frame {start}, {args.num_steps} steps",
                                  sim_id.split("_Ax")[0], out, args)
        rows.append({"sim_id": sim_id, "mach": srba_mach(sim_id), "bubbles": srba_bubbles(sim_id), "scores": scores})
        partial = score_file.with_suffix(".tmp")
        partial.write_text(json.dumps({"settings": settings, "rows": rows}))
        partial.replace(score_file)
        print(f"[shard {args.shard}: {count}] {sim_id[:22]}: " + ", ".join(
            f"from {s}: {scores[f'from{s}']['vrmse']:.3f} (copy {scores[f'copy{s}']['vrmse']:.3f})" for s in STARTS)
            + f", round trip {scores['roundtrip']['vrmse']:.3f} ({time.time() - sim_started:.0f} s)", flush=True)
    print(f"done after {(time.time() - started) / 60:.1f} min", flush=True)


def report(out: Path) -> None:
    rows = [row for path in sorted(out.glob("scores_shard*.json")) for row in json.loads(path.read_text())["rows"]]
    settings = json.loads(next(out.glob("scores_shard*.json")).read_text())["settings"]
    metrics = ("vrmse", "rmse", "ssim", "mlw")
    ms = lambda v: f"{np.mean(v):.3f} ± {np.std(v):.3f}"
    lines = ["# MAGI-1 Euler model on 2D_SRBA_OOOO, no SRBA training", "",
             f"{len(rows)} test sims. Checkpoint `{settings['dit_ckpt']}`, VAE `{settings['vae_ckpt']}`, "
             f"{settings['num_steps']} steps, shift {settings['shift']:g}, gamma {settings['gamma']}. SRBA in Euler's "
             f"units: rho_ref {settings['rho_ref']} kg/m^3, u_ref {settings['u_ref']} m/s "
             "(magi_finetuning/eval/srba_zero_shot.py). Frame s given; scored on frames s+10, s+20, ... <= 100, "
             "normalized (F3), clamped; mean ± std over sims. \"copy\" = frame s for every later frame.", "",
             "| prediction | VRMSE | RMSE | 1-SSIM | MLW | all-frames VRMSE |", "|---|---|---|---|---|---|"]
    names = ["roundtrip"] + [f"{kind}{s}" for s in settings["starts"] for kind in ("from", "copy")]
    label = lambda n: ("VAE round trip (frames 1..100)" if n == "roundtrip" else
                       f"model from frame {n[4:]}" if n.startswith("from") else f"copy frame {n[4:]}")
    for name in names:
        lines.append(f"| {label(name)} | " + " | ".join(ms([r["scores"][name][m] for r in rows]) for m in metrics)
                     + f" | {ms([r['scores'][name]['all_frames'] for r in rows])} |")
    lines += ["", "Model against copy, paired per sim (VRMSE; negative = the model is better):", "",
              "| start | difference | sims where the model is better |", "|---|---|---|"]
    for s in settings["starts"]:
        d = np.array([r["scores"][f"from{s}"]["vrmse"] - r["scores"][f"copy{s}"]["vrmse"] for r in rows])
        lines.append(f"| {s} | {d.mean():+.3f} ± {d.std() / np.sqrt(len(d)):.3f} | {(d < 0).sum()} of {len(d)} |")
    lines += ["", "VRMSE by Mach number:", "",
              "| Mach | sims | round trip | " + " | ".join(f"model / copy from {s}" for s in settings["starts"]) + " |",
              "|---|---|---|" + "---|" * len(settings["starts"])]
    for mach in sorted({r["mach"] for r in rows}):
        group = [r for r in rows if r["mach"] == mach]
        cell = lambda n: f"{np.mean([r['scores'][n]['vrmse'] for r in group]):.3f}"
        lines.append(f"| {mach} | {len(group)} | {cell('roundtrip')} | "
                     + " | ".join(f"{cell(f'from{s}')} / {cell(f'copy{s}')}" for s in settings["starts"]) + " |")
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def make_video_stats(path: str) -> None:
    """Colour limits of the videos: statistics of SRBA in Euler's units over one train sim of each (Mach, bubble
    count) group, in the format of rollout_video_stats.json."""
    srba = DATASETS["srba"]
    dataset = srba.reader(srba.train_h5, 101)
    fields = torch.cat([srba_as_euler(dataset[i], RHO_REF, U_REF)[:, ::5] for i in range(0, len(dataset), 16)], dim=1)
    stats = {}
    for name, x in zip(EULER_NAMES, fields):
        x = x.flatten().double()
        sample = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:2_000_000]]
        stats[name] = {"mean": x.mean().item(), "std": x.std().item(), "min": x.min().item(), "max": x.max().item(),
                       "p0_5": sample.quantile(0.005).item(), "p99_5": sample.quantile(0.995).item(),
                       "unit": "SRBA in Euler units", "signed": name.startswith("momentum")}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def main():
    args = parse_args()
    if args.make_video_stats:
        return make_video_stats(args.make_video_stats)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        return report(out)
    score_shard(args, out)


if __name__ == "__main__":
    main()
