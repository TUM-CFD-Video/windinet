"""Single-frame VAE round trip on a dataset's test sims (MAGI_DATASET; written for 2D_SRBA_OOOO), 2026-11-19.

Every frame 0..100 is encoded alone as MAGI-1 encodes an image (repeated 4x -> one latent frame,
vae.reconstruct_frames) and decoded to 4 frames; the first of the 4 is the reconstruction (what a one-step
[1, 1, s] model's decoded latent gives), the mean of the 4 is scored as well. Scores like evaluate.benchmark:
frames 10, 20, ..., 90, normalized (the VAE's own normalization), clamped to [-1, 1]; plus the VRMSE over all
101 frames. Videos (truth | reconstruction | error, physical units, x to the right) of --video-sims.

    MAGI_DATASET=srba python -m magi_finetuning.eval.srba_vae_eval --vae-ckpt <vae_best> --out <dir> --shard i --num-shards n
    MAGI_DATASET=srba python -m magi_finetuning.eval.srba_vae_eval --out <dir> --report-only
    MAGI_DATASET=srba python -m magi_finetuning.eval.srba_vae_eval --make-video-stats <json>      (CPU, once)
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from magi_finetuning.datasets import active
from magi_finetuning.settings import OUTPUTS

SCORE_FRAMES = list(range(10, 91, 10))
FRAME_DT = {"srba": 0.7e-6}  # physical seconds per frame
VIDEO_SECONDS = 12.0  # length of a 101-frame video


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--vae-ckpt", default=None)
    p.add_argument("--out", default=None)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--video-sims", nargs="*", default=[], metavar="NAME=SIM_ID")
    p.add_argument("--video-stats", default=str(OUTPUTS / "srba" / "srba_video_stats.json"))
    p.add_argument("--frames-per-batch", type=int, default=17)
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--make-video-stats", default=None, metavar="JSON")
    return p.parse_args()


@torch.no_grad()
def round_trip(vae, x, frames_per_batch):
    """x (1, C, T, H, W) normalized -> (first decoded frame, mean of the 4), each (1, C, T, H, W)."""
    from magi_finetuning.vae import reconstruct_frames

    first, mean = [], []
    for start in range(0, x.shape[2], frames_per_batch):
        part = x[:, :, start:start + frames_per_batch]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            rec, _ = reconstruct_frames(vae, part)
        rec = rec.float().view(1, x.shape[1], part.shape[2], 4, *x.shape[3:])
        first.append(rec[:, :, :, 0]), mean.append(rec.mean(dim=3))
    return torch.cat(first, dim=2), torch.cat(mean, dim=2)


def scored(prediction, truth, ssim_fn):
    from magi_finetuning.eval.report import benchmark_metrics, vrmse

    index = torch.tensor(SCORE_FRAMES, device=truth.device)
    result = benchmark_metrics(prediction.index_select(2, index).clamp(-1, 1),
                               truth.index_select(2, index).clamp(-1, 1), ssim_fn)
    result["all_frames"] = sum(vrmse(prediction, truth)) / truth.shape[1]
    result["per_channel_all_frames"] = vrmse(prediction, truth)
    return result


def score_shard(args, out: Path) -> None:
    from magi_finetuning.data import Normalization
    from magi_finetuning.vae import load_vae
    from windinet.losses import SSIMLoss
    from windinet.video import write_video

    started = time.time()
    spec = active()
    dataset = spec.reader(spec.test_h5, spec.num_frames)
    videos = {entry.split("=")[-1]: entry.split("=")[0] for entry in args.video_sims}
    if set(videos) - set(dataset.ids):
        raise ValueError(f"--video-sims not in test.h5: {sorted(set(videos) - set(dataset.ids))}")
    stats = None
    if videos:
        saved = json.loads(Path(args.video_stats).read_text())
        stats = [saved[name] for name in spec.channels]
        (out / "videos").mkdir(exist_ok=True)
    order = sorted(range(len(dataset)), key=lambda i: dataset.ids[i] not in videos)
    mine = order[args.shard::args.num_shards]

    torch.cuda.set_device(0)
    vae = load_vae(args.vae_ckpt)
    normalization = Normalization.of_vae_checkpoint(args.vae_ckpt)
    if normalization.channels != tuple(spec.channels):
        raise ValueError(f"{args.vae_ckpt} was trained on channels {normalization.channels}, not {spec.channels}")
    ssim_fn = SSIMLoss(channels=len(spec.channels)).cuda()
    print(f"loaded after {time.time() - started:.0f} s; {normalization.describe()}; {len(mine)} sims", flush=True)

    rows = []
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, mine), batch_size=None, num_workers=4)
    for count, sample in enumerate(loader, 1):
        sim_started = time.time()
        sim_id = sample["id"]
        physical = torch.stack([sample[c] for c in spec.channels])[None].cuda().float()
        truth = normalization.apply(physical)
        first, mean4 = round_trip(vae, truth, args.frames_per_batch)
        scores = {"first_of_4": scored(first, truth, ssim_fn), "mean_of_4": scored(mean4, truth, ssim_fn)}
        rows.append({"sim_id": sim_id, "scalars": spec.conditioning(sim_id), "scores": scores})
        if sim_id in videos:  # physical units, (T, C, y, x) so x runs to the right
            show = lambda f: normalization.invert(f)[0].permute(1, 0, 3, 2).cpu().numpy()
            times = FRAME_DT.get(spec.name, 1.0) * np.arange(truth.shape[2])
            write_video(show(truth), show(first), times, list(spec.channels), stats,
                        out / "videos" / f"{videos[sim_id]}_vae_round_trip".replace(".", "_"),
                        title=f"single-frame VAE round trip, {sim_id.split('_Ax')[0]}",
                        slowdown=VIDEO_SECONDS / (times[-1] - times[0]), save_json=True)
        (out / f"scores_shard{args.shard}.json").write_text(json.dumps(rows))
        print(f"[shard {args.shard}: {count}/{len(mine)}] {sim_id[:22]}: VRMSE {scores['first_of_4']['vrmse']:.4f} "
              f"(mean of 4 {scores['mean_of_4']['vrmse']:.4f}), all frames {scores['first_of_4']['all_frames']:.4f} "
              f"({time.time() - sim_started:.0f} s)", flush=True)
    print(f"done after {(time.time() - started) / 60:.1f} min", flush=True)


def report(out: Path) -> None:
    spec = active()
    rows = [row for path in sorted(out.glob("scores_shard*.json")) for row in json.loads(path.read_text())]
    ms = lambda v: f"{np.mean(v):.4f} ± {np.std(v):.4f}"
    lines = [f"# Single-frame VAE round trip, {spec.name} test set ({len(rows)} sims)", "",
             "Every frame encoded alone (repeated 4x -> one latent) and decoded to 4 frames. Frames 10, 20, ..., 90, "
             "normalized, clamped; mean ± std over sims (magi_finetuning/eval/srba_vae_eval.py).", "",
             "| reconstruction | VRMSE | RMSE | 1-SSIM | MLW | all-frames VRMSE |", "|---|---|---|---|---|---|"]
    for name in ("first_of_4", "mean_of_4"):
        lines.append(f"| {name.replace('_', ' ')} | " + " | ".join(ms([r["scores"][name][m] for r in rows])
                                                                for m in ("vrmse", "rmse", "ssim", "mlw"))
                     + f" | {ms([r['scores'][name]['all_frames'] for r in rows])} |")
    per_channel = np.mean([r["scores"]["first_of_4"]["per_channel_all_frames"] for r in rows], axis=0)
    lines += ["", "All-frames VRMSE per channel (first of 4): "
              + ", ".join(f"{c} {v:.4f}" for c, v in zip(spec.channels, per_channel)), "",
              "By group (" + ", ".join(spec.scalars) + "), VRMSE (first of 4):", ""]
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r["scalars"][:1]), []).append(r["scores"]["first_of_4"]["vrmse"])
    lines += [f"- {spec.scalars[0]} {k[0]:g}: {np.mean(v):.4f} ({len(v)} sims)" for k, v in sorted(groups.items())]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def make_video_stats(path: str) -> None:
    """Colour limits of the videos: physical statistics over one train sim of each group, every 5th frame, in the
    format of rollout_video_stats.json (velocities signed)."""
    spec = active()
    dataset = spec.reader(spec.train_h5, spec.num_frames)
    picked = {}
    for i, sim_id in enumerate(dataset.ids):
        picked.setdefault(spec.group(sim_id), i)
    fields = {c: [] for c in spec.channels}
    for i in picked.values():
        sample = dataset[i]
        for c in spec.channels:
            fields[c].append(sample[c][::5].flatten())
    stats = {}
    for c, parts in fields.items():
        x = torch.cat(parts).double()
        sample = x[torch.randperm(len(x), generator=torch.Generator().manual_seed(0))[:2_000_000]]
        stats[c] = {"mean": x.mean().item(), "std": x.std().item(), "min": x.min().item(), "max": x.max().item(),
                    "p0_5": sample.quantile(0.005).item(), "p99_5": sample.quantile(0.995).item(),
                    "unit": {"density": "kg/m^3", "pressure": "Pa"}.get(c, "m/s"), "signed": c.startswith("velocity")}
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
