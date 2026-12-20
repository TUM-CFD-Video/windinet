"""Test-set rollouts of a one-step [1, 1, s] model (train/train_onestep.py checkpoint): every test sim rolled out
from frame 0 (packed, 4 Euler steps per step, shift 5), scored like evaluate.benchmark on frames 10..90
(normalized, clamped), and videos (truth | prediction | error, physical units, x to the right) of --video-sims.

    MAGI_DATASET=srba python -m magi_finetuning.eval.onestep_eval --ckpt <ckpt_dir>/lora_best.safetensors --out <dir> \
        --shard i --num-shards n [--video-sims NAME=SIM_ID ...];  then  --out <dir> --report-only
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from magi_finetuning.datasets import active
from magi_finetuning.eval.srba_vae_eval import FRAME_DT, VIDEO_SECONDS
from magi_finetuning.settings import OUTPUTS

SCORE_FRAMES = list(range(10, 91, 10))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--video-sims", nargs="*", default=[])
    p.add_argument("--video-stats", default=str(OUTPUTS / "srba" / "srba_video_stats.json"))
    p.add_argument("--report-only", action="store_true")
    p.add_argument("--chunk", type=int, default=16, help="sims rolled out together")
    p.add_argument("--vae-ckpt", default=None, help="default: the DiT's own (args.yaml)")
    p.add_argument("--ensemble-y", action="store_true",
                   help="SRBA: also roll out from the y-mirrored frame 0 and score the mean of the two rollouts")
    p.add_argument("--ensemble-d4", action="store_true",
                   help="SRBA, a --d4-shock model: roll out under all 8 symmetries (each with its shock direction) "
                        "and score the mean of the 8, mapped back")
    p.add_argument("--member-videos", action="store_true", help="with an ensemble: a video of every orientation")
    p.add_argument("--panel-sims", nargs="*", default=[],
                   help="NAME=SIM_ID: save truth / VAE round trip / one rollout / 8-way mean (needs --ensemble-d4) of "
                        "every frame and plot them (eval/panel4.py) in <out>/panels")
    p.add_argument("--sampler-steps", type=int, default=4, help="Euler steps per rollout step (training eval: 4)")
    p.add_argument("--only-sims", nargs="*", default=None, help="roll out only these test sims (quick looks)")
    p.add_argument("--vae-sym-check", action="store_true",
                   help="SRBA: VAE round trip of the true frames under each of the 8 symmetries (shock-frame channels)")
    p.add_argument("--detail-metrics", action="store_true",
                   help="with --ensemble-d4: fine-scale power (k >= 32 cycles per domain, eval.panel4.BANDS) of the single "
                        "rollout, the 8-way per-pixel median and the 8-way mean relative to the truth's, and the CRPS of "
                        "the 8 members")
    p.add_argument("--median-videos", action="store_true", help="with an ensemble: also a video of the per-pixel median")
    p.add_argument("--dump-sims", nargs="*", default=[],
                   help="NAME=SIM_ID: save truth / single / median / mean, frames 0, s, 2s, ... (normalized, float16), as "
                        "<out>/dumps/<NAME>.npz (eval/sampler_steps.py compares runs with them)")
    p.add_argument("--stride", type=int, default=None,
                   help="roll out with this stride (default: the run's); another one only for a Δt model (train_onestep "
                        "--strides); scored on its predicted frames within 10..90")
    p.add_argument("--subset-frames", nargs="*", type=int, default=[],
                   help="also score the single rollout, 8-way median and mean on only these predicted frames (row "
                        "'subset'), e.g. 20 40 60 80 to compare models of different strides on the same true frames")
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if args.report_only:
        return report(out)

    from magi_finetuning.data import Normalization
    from magi_finetuning.dit import load_trained_dit
    from magi_finetuning.eval.report import benchmark_metrics
    from magi_finetuning.onestep import rollout
    from magi_finetuning.datasets import SHOCK_SYMMETRIES, shock_direction, shock_transform
    from magi_finetuning.train.train_onestep import encode_frames
    from magi_finetuning.utils.runtime import init_magi_parallel_state
    from magi_finetuning.vae import load_vae
    from windinet.losses import SSIMLoss
    from windinet.video import write_video

    run = yaml.safe_load((Path(args.ckpt).parent / "args.yaml").read_text())
    spec, stride = active(), args.stride or run["stride"]
    history = run.get("history", 1)  # [H, 1, s] models (train_onestep --history)
    has_dt = "dt" in run["scalar_names"]  # Δt models (train_onestep --strides): the stride is an input
    if stride != run["stride"] and not has_dt:
        raise ValueError(f"--stride {stride}: the model was trained for stride {run['stride']} only (no dt input)")
    dt = [float(stride)] if has_dt else []
    torch.cuda.set_device(0)
    init_magi_parallel_state()
    model, magi_config, _ = load_trained_dit(args.ckpt, (run["scalar_names"], run["scalar_ranges"],
                                                         run.get("time_features", 0)), run.get("arch"))
    vae_ckpt = args.vae_ckpt or run["vae_ckpt"]  # --vae-ckpt: another VAE with the same latent space (plug-in test)
    vae = load_vae(vae_ckpt)
    normalization = Normalization.of_vae_checkpoint(vae_ckpt)
    scale, clean_t = magi_config.runtime_config.scale_factor, magi_config.runtime_config.clean_t
    ssim_fn = SSIMLoss(channels=len(spec.channels)).cuda()
    videos = {e.split("=")[-1]: e.split("=")[0] for e in args.video_sims}
    stats = [json.loads(Path(args.video_stats).read_text())[c] for c in spec.channels] if videos else None
    (out / "videos").mkdir(exist_ok=True)

    dataset = spec.reader(spec.test_h5, spec.num_frames)
    panels = {e.split("=")[-1]: e.split("=")[0] for e in args.panel_sims}
    dumps = {e.split("=")[-1]: e.split("=")[0] for e in args.dump_sims}
    if args.detail_metrics and not args.ensemble_d4:
        raise ValueError("--detail-metrics needs --ensemble-d4 (median, mean and CRPS of the 8 orientations)")
    if panels and not args.ensemble_d4:
        raise ValueError("--panel-sims needs --ensemble-d4 (its 4th panel is the 8-way mean)")
    keep = range(len(dataset)) if args.only_sims is None else \
        [i for i in range(len(dataset)) if dataset.ids[i] in args.only_sims]
    mine = sorted(keep, key=lambda i: dataset.ids[i] not in videos)[args.shard::args.num_shards]
    steps = (spec.num_frames - 1) // stride  # SRBA (93 frames): 9 steps of 10 -> frames 10..90
    frames = [stride * (k + 1) for k in range(steps)]
    if not set(args.subset_frames) <= set(frames):
        raise ValueError(f"--subset-frames {args.subset_frames}: not all predicted (stride {stride}: {frames})")
    score_frames = [f for f in frames if 10 <= f <= 90]  # stride 10: frames 10, 20, ..., 90 (SCORE_FRAMES)
    picked = [frames.index(f) for f in score_frames]
    if args.panel_sims and history > 1:
        raise ValueError("--panel-sims: the teacher-forced panels are for history 1 models")
    time_scalar = "frame" in run["scalar_names"]

    def decode(z):  # (16, steps, h, w) scaled latents -> (1, C, steps, H, W) normalized fields
        with torch.no_grad():
            return vae.decoder((z / scale).transpose(0, 1)[:, :, None].bfloat16())[:, :, 0].float().transpose(0, 1)[None]

    # SRBA symmetries in the shock's frame (train_onestep.shock_transform), applied to normalized fields: velocityY's
    # mean is ~1e-4 of its std, so negating it normalized = negating it physically
    perp = spec.channels.index("velocityY") if "velocityY" in spec.channels else None
    sym = lambda f, s, inverse=False: shock_transform(f, s, perp, inverse)
    has_direction = "shock_dx" in run["scalar_names"]
    direction = lambda s: shock_direction(s) if has_direction else []
    members = [] if not (args.ensemble_y or args.ensemble_d4) else \
        [(False, False, True)] if args.ensemble_y else SHOCK_SYMMETRIES[1:]  # besides the identity
    if args.ensemble_d4 and not has_direction:
        raise ValueError("--ensemble-d4 needs a model conditioned on the shock direction (train_onestep --d4-shock)")

    rows = []
    for lo in range(0, len(mine), args.chunk):  # --chunk sims rolled out together (Euler: 125 per shard)
        truths, ids = [], []
        for i in mine[lo:lo + args.chunk]:
            sample = dataset[i]
            truths.append(normalization.apply(torch.stack([sample[c] for c in spec.channels])[None].cuda().float()))
            ids.append(sample["id"])
        truth = torch.cat(truths)  # (N, C, 101, H, W)
        scalars = torch.tensor([spec.conditioning(s) + direction((False, False, False)) + dt for s in ids], device="cuda")
        start = torch.cat([encode_frames(vae, t[None], [0], scale) for t in truth])  # frame 0 of each sim
        torch.manual_seed(42 + lo)  # lo = 0: as before chunking
        latents = rollout(model, start, scalars, steps, stride, num_steps=args.sampler_steps, shift=5.0, clean_t=clean_t,
                          time_scalar=time_scalar, history=history)  # (N, 16, steps, h, w)
        member_latents = []  # ensemble: rollouts from the transformed frame 0 (with its shock direction)
        for s in members:
            start_s = torch.cat([encode_frames(vae, sym(t[None, :, :1], s), [0], scale) for t in truth])
            scalars_s = torch.tensor([spec.conditioning(i) + direction(s) + dt for i in ids], device="cuda")
            member_latents.append(rollout(model, start_s, scalars_s, steps, stride, num_steps=args.sampler_steps, shift=5.0,
                                          clean_t=clean_t, time_scalar=time_scalar, history=history))
        for n, sim_id in enumerate(ids):
            pred = decode(latents[n])
            target = truth[n:n + 1, :, score_frames].clamp(-1, 1)
            score = benchmark_metrics(pred[:, :, picked].clamp(-1, 1), target, ssim_fn)
            # offset check: the same predictions against true frames 10k + 2 (the pace check's +2 frame lead)
            offset = benchmark_metrics(pred[:, :, picked].clamp(-1, 1),
                                       truth[n:n + 1, :, [f + 2 for f in score_frames]].clamp(-1, 1), ssim_fn)
            # VAE round trip of the true scored frames: the floor any DiT is scored against
            with torch.no_grad():
                rt = encode_frames(vae, truth[n:n + 1], score_frames, scale) / scale  # (K, 16, 1, h, w)
                rt = vae.decoder(rt.bfloat16())[:, :, 0].float().transpose(0, 1)[None]  # (1, C, K, H, W)
            roundtrip = benchmark_metrics(rt.clamp(-1, 1), target, ssim_fn)
            checker = {name: checkerboard(f) for name, f in
                       (("pred", pred[:, :, picked]), ("roundtrip", rt), ("truth", truth[n:n + 1, :, score_frames]))}
            row = {"sim_id": sim_id, "scalars": spec.conditioning(sim_id), "scores": score, "score_frames": score_frames,
                   "matched": matched_frames(pred[0], truth[n]), "frames": frames,
                   "offset2": offset, "roundtrip": roundtrip, "checker": checker,
                   "grid": {"pred": grid_ratio(pred[:, :, picked] - target), "roundtrip": grid_ratio(rt - target)}}
            if members:  # each member mapped back, scored alone (mean over members) and as the ensemble mean
                preds = [pred] + [sym(decode(z[n]), s, inverse=True) for s, z in zip(members, member_latents)]
                ens = torch.stack(preds).mean(dim=0)
                alone = [benchmark_metrics(q[:, :, picked].clamp(-1, 1), target, ssim_fn) for q in preds[1:]]
                row["members"] = {m: float(np.mean([a[m] for a in alone])) for m in alone[0]}
                row["ensemble"] = benchmark_metrics(ens[:, :, picked].clamp(-1, 1), target, ssim_fn)
                row["ensemble_size"] = len(preds)
                # per orientation (identity first, then members): VRMSE and the matched true frame per step
                row["member_vrmse"] = [score["vrmse"]] + [a["vrmse"] for a in alone]
                row["member_matched"] = [matched_frames(q[0], truth[n]) for q in preds]
                med = torch.stack(preds).median(dim=0).values  # per pixel: outvotes a member that went wrong
                row["median"] = benchmark_metrics(med[:, :, picked].clamp(-1, 1), target, ssim_fn)
                # robust: drop the members far from the per-pixel median (> 2x the median member's distance), mean of the rest
                dist = torch.stack([(q - med).pow(2).mean() for q in preds])
                keep = [q for q, d in zip(preds, dist) if d <= 2 * dist.median()]
                robust = torch.stack(keep).mean(dim=0)
                row["robust"] = benchmark_metrics(robust[:, :, picked].clamp(-1, 1), target, ssim_fn)
                row["robust_kept"] = len(keep)
                row["checker"]["ensemble"] = checkerboard(ens[:, :, picked])
                row["grid"]["ensemble"] = grid_ratio(ens[:, :, picked] - target)
                if args.detail_metrics:
                    row["fine"] = {name: fine_power_ratio(q[:, :, picked].clamp(-1, 1), target)
                                   for name, q in (("single", pred), ("median", med), ("mean", ens))}
                    row["crps"] = crps_ensemble(torch.stack([q[:, :, picked] for q in preds]).clamp(-1, 1), target)
                    # Lars's LDE and front shift (eval/lars_metrics.py), on the scored frames as one trajectory
                    row["lars"] = {name: lars_detail(q.clamp(-1, 1), target) for name, q in
                                   (("single", pred[:, :, picked]), ("median", med[:, :, picked]),
                                    ("mean", ens[:, :, picked]), ("roundtrip", rt))}
            if args.subset_frames:  # the same true frames for every model, whatever its stride
                idx, sub_truth = [frames.index(f) for f in args.subset_frames], truth[n:n + 1, :, args.subset_frames]
                sources = [("single", pred)] + ([("median", med), ("mean", ens)] if members else [])
                row["subset"] = {"frames": args.subset_frames, **{
                    name: benchmark_metrics(q[:, :, idx].clamp(-1, 1), sub_truth.clamp(-1, 1), ssim_fn)
                    for name, q in sources}}
            if sim_id in dumps:
                as16 = lambda f: f[0].cpu().numpy().astype(np.float16)
                parts = {"truth": as16(truth[n:n + 1, :, [0] + frames]),
                         "single": as16(torch.cat([truth[n:n + 1, :, :1], pred], dim=2))}
                if members:
                    parts["median"] = as16(torch.cat([truth[n:n + 1, :, :1], med], dim=2))
                    parts["mean"] = as16(torch.cat([truth[n:n + 1, :, :1], ens], dim=2))
                (out / "dumps").mkdir(exist_ok=True)
                np.savez_compressed(out / "dumps" / dumps[sim_id].replace(".", "_"), frames=np.array([0] + frames),
                                    channels=np.array(list(spec.channels)), sim_id=np.array(sim_id),
                                    sampler_steps=np.array(args.sampler_steps), **parts)
            if sim_id in panels:  # every predicted frame from the 4 sources, then the plots (eval/panel4.py)
                from magi_finetuning.eval.panel4 import write_panels
                with torch.no_grad():
                    z = encode_frames(vae, truth[n:n + 1], frames, scale) / scale
                    rt_all = vae.decoder(z.bfloat16())[:, :, 0].float().transpose(0, 1)[None]
                    # teacher forced: every true frame k - stride -> frame k, one step, with 4 and 64 sampler steps
                    starts = encode_frames(vae, truth[n:n + 1], [f - stride for f in frames], scale)  # (steps, 16, 1, h, w)
                    forced = {}
                    for num_steps in (4, 64):
                        torch.manual_seed(0)
                        z = rollout(model, starts, scalars[n:n + 1].expand(len(frames), -1), 1, stride,
                                    num_steps=num_steps, shift=5.0, clean_t=clean_t, time_scalar=time_scalar)
                        forced[num_steps] = decode(z[:, :, 0].transpose(0, 1))  # (1, C, steps, H, W)
                as16 = lambda f: f[0].clamp(-1.5, 1.5).cpu().numpy().astype(np.float16)
                (out / "panels").mkdir(exist_ok=True)
                path = out / "panels" / f"{panels[sim_id]}".replace(".", "_")
                np.savez_compressed(path, truth=as16(truth[n:n + 1, :, frames]), roundtrip=as16(rt_all),
                                    forced64=as16(forced[64]), forced4=as16(forced[4]), single=as16(pred), ensemble=as16(ens), frames=np.array(frames),
                                    channels=np.array(list(spec.channels)),
                                    title=np.array(f"{Path(args.ckpt).parent.name}, {sim_id.split('_Ax')[0]}"))
                write_panels(path.with_suffix(".npz"))
            if args.vae_sym_check:  # VAE round trip of the true frames under each of the 8 symmetries, mapped back
                row["vae_sym"] = []
                for s in SHOCK_SYMMETRIES:
                    with torch.no_grad():
                        z = encode_frames(vae, sym(truth[n:n + 1], s), score_frames, scale) / scale
                        back = sym(vae.decoder(z.bfloat16())[:, :, 0].float().transpose(0, 1)[None], s, inverse=True)
                    row["vae_sym"].append(benchmark_metrics(back.clamp(-1, 1), target, ssim_fn)["vrmse"])
            rows.append(row)
            print(f"[shard {args.shard}] {sim_id[:22]}: VRMSE {score['vrmse']:.4f}", flush=True)
            if sim_id in videos:  # frames 0, s, 2s, ... (frame 0 given), physical, (T, C, y, x)
                shown = [0] + frames
                show = lambda f: normalization.invert(f)[0].permute(1, 0, 3, 2).cpu().numpy()
                pred_all = torch.cat([truth[n:n + 1, :, :1], pred], dim=2)
                times = FRAME_DT.get(spec.name, 1.0) * np.array(shown)
                write_video(show(truth[n:n + 1, :, shown]), show(pred_all), times, list(spec.channels), stats,
                            out / "videos" / f"{videos[sim_id]}_onestep_s{stride}".replace(".", "_"),
                            title=f"{Path(args.ckpt).parent.name}, {sim_id.split('_Ax')[0]}",
                            slowdown=VIDEO_SECONDS / (times[-1] - times[0]), save_json=True)
                if members and args.member_videos:  # every orientation alone, mapped back
                    for s, q in zip([(False, False, False)] + members, preds):
                        tag = "".join(c for c, on in zip("SXY", s) if on) or "identity"
                        write_video(show(truth[n:n + 1, :, shown]), show(torch.cat([truth[n:n + 1, :, :1], q], dim=2)),
                                    times, list(spec.channels), stats,
                                    out / "videos" / f"{videos[sim_id]}_member_{tag}".replace(".", "_"),
                                    title=f"{Path(args.ckpt).parent.name}, orientation {tag}, {sim_id.split('_Ax')[0]}",
                                    slowdown=VIDEO_SECONDS / (times[-1] - times[0]), save_json=False)
                if members and args.median_videos:  # the same, prediction = the per-pixel median of the members
                    write_video(show(truth[n:n + 1, :, shown]), show(torch.cat([truth[n:n + 1, :, :1], med], dim=2)),
                                times, list(spec.channels), stats,
                                out / "videos" / f"{videos[sim_id]}_onestep_s{stride}_median{len(preds)}".replace(".", "_"),
                                title=f"{Path(args.ckpt).parent.name}, {len(preds)}-way per-pixel median, "
                                      f"{args.sampler_steps} sampler steps, {sim_id.split('_Ax')[0]}",
                                slowdown=VIDEO_SECONDS / (times[-1] - times[0]), save_json=False)
                if members:  # the same, prediction = the robust ensemble mean
                    write_video(show(truth[n:n + 1, :, shown]), show(torch.cat([truth[n:n + 1, :, :1], robust], dim=2)),
                                times, list(spec.channels), stats,
                                out / "videos" / f"{videos[sim_id]}_onestep_s{stride}_ens{len(preds)}".replace(".", "_"),
                                title=f"{Path(args.ckpt).parent.name}, robust {len(preds)}-way ensemble, {sim_id.split('_Ax')[0]}",
                                slowdown=VIDEO_SECONDS / (times[-1] - times[0]), save_json=True)
        del truth, latents
    (out / f"scores_shard{args.shard}.json").write_text(json.dumps({"ckpt": args.ckpt, "rows": rows}))


def fine_power_ratio(pred, truth, k_min: int = 32) -> list[float]:
    """Per channel: power at wavenumbers |k| >= k_min (cycles per domain, |k| rounded as eval.panel4.radial_spectrum)
    of the prediction / the truth's, summed over the frames (1, C, K, H, W); 1 = all the truth's fine detail,
    < 1 = smoothed, > 1 = noise added. Mean removal (panel4) only touches k = 0."""
    h, w = pred.shape[-2:]
    kx = torch.fft.fftfreq(h, device=pred.device) * h
    ky = torch.fft.fftfreq(w, device=pred.device) * w
    fine = torch.round(torch.hypot(*torch.meshgrid(kx, ky, indexing="ij"))) >= k_min
    power = lambda f: (torch.fft.fft2(f.float()).abs().pow(2) * fine).sum(dim=(0, 2, 3, 4))  # (C,)
    return (power(pred) / power(truth)).tolist()


def lars_detail(pred, truth) -> dict:
    """Lars's LDE and front shift (pixels) per channel of one sim: pred, truth (1, C, K, H, W) -> his [K, C, H, W]."""
    from magi_finetuning.eval.lars_metrics import lde, shift

    p, t = pred[0].transpose(0, 1).float(), truth[0].transpose(0, 1).float()
    return {"lde": lde(p, t).tolist(), "shift": shift(p, t).tolist()}


def crps_ensemble(members, truth) -> list[float]:
    """Per channel: CRPS of an ensemble, members (M, 1, C, K, H, W) against truth (1, C, K, H, W), per pixel
    mean_i |X_i - y| - 1/2 mean_ij |X_i - X_j| (the standard estimator, 1 / M^2), averaged over frames and pixels.
    Same units as the fields (normalized); a single deterministic member gives the MAE."""
    skill = (members - truth[None]).abs().mean(dim=0)
    spread = torch.stack([(members - m[None]).abs().mean(dim=0) for m in members]).mean(dim=0)
    return (skill - 0.5 * spread).mean(dim=(0, 2, 3, 4)).tolist()


def checkerboard(fields) -> list[float]:
    """Per channel: RMS of the 2x2 checkerboard filter [[1, -1], [-1, 1]] / 4 over (1, C, K, H, W) normalized fields,
    the pixel-scale (Nyquist) pattern a VAE decoder leaves; compare prediction / VAE round trip / truth."""
    c = (fields[..., :-1, :-1] - fields[..., 1:, :-1] - fields[..., :-1, 1:] + fields[..., 1:, 1:]) / 4
    return c.pow(2).mean(dim=(0, 2, 3, 4)).sqrt().tolist()


def grid_ratio(error) -> list[float]:
    """Per channel: the latent-grid pattern of an error (1, C, K, H, W). The VAE works on 8x8 pixel cells, so a pattern
    repeating every 8 pixels puts its power on the spectral lines at multiples of H/8 cycles; returned: power on those
    lines / power on their neighbouring lines (~1: no grid pattern, > 1: one)."""
    power = torch.fft.fft2(error.float()).abs().pow(2).mean(dim=(0, 2))  # (C, H, W)
    period = power.shape[-1] // 8
    lines = torch.arange(period, power.shape[-1], period, device=power.device)
    on_line = lambda i: power[:, i, :].sum(dim=(1, 2)) + power[:, :, i].sum(dim=(1, 2))
    return (on_line(lines) / ((on_line(lines - 1) + on_line(lines + 1)) / 2)).tolist()


def extra_lines(rows, channels) -> list[str]:
    """Offset check (vs true frames 10k + 2), the VAE round trip of the true frames, and the checkerboard table."""
    ms = lambda v: f"{np.mean(v):.4f} ± {np.std(v):.4f}"
    metrics = ("vrmse", "rmse", "ssim", "mlw")
    lines = ["", "## Offset check and VAE round trip", "", "| scored | VRMSE | RMSE | 1-SSIM | MLW |", "|---|---|---|---|---|"]
    scored = [("prediction vs frames 10k", "scores"), ("prediction vs frames 10k + 2", "offset2"),
              ("VAE round trip of frames 10k", "roundtrip")]
    if "ensemble" in rows[0]:
        size = rows[0]["ensemble_size"]
        scored[1:1] = [("ensemble members alone (mean over the transformed ones)", "members"),
                       (f"{size}-way ensemble (mean of the {size} rollouts)", "ensemble")]
        if "median" in rows[0]:
            scored.insert(3, (f"{size}-way ensemble (per-pixel median)", "median"))
        if "robust" in rows[0]:
            scored.insert(4, ("robust ensemble (outlier members dropped, mean of the rest)", "robust"))
    for label, key in scored:
        lines.append(f"| {label} | " + " | ".join(ms([r[key][m] for r in rows]) for m in metrics) + " |")
    groups = {}
    for r in rows:
        groups.setdefault(r["scalars"][0], []).append((r["scores"]["vrmse"], r["offset2"]["vrmse"], r["roundtrip"]["vrmse"]))
    lines += ["", f"| {active().scalars[0]} | VRMSE vs 10k | vs 10k + 2 | VAE round trip |", "|---|---|---|---|"]
    lines += [f"| {k:g} | " + " | ".join(f"{x:.4f}" for x in np.mean(v, axis=0)) + " |" for k, v in sorted(groups.items())]
    lines += ["", "Checkerboard amplitude (RMS of the 2x2 [[1,-1],[-1,1]]/4 filter, normalized units):", "",
              "| | " + " | ".join(channels) + " |", "|---|" + "---|" * len(channels)]
    for name in ("pred", "ensemble", "roundtrip", "truth") if "ensemble" in rows[0] else ("pred", "roundtrip", "truth"):
        lines.append(f"| {name} | " + " | ".join(f"{x:.4f}" for x in np.mean([r["checker"][name] for r in rows], axis=0)) + " |")
    if "member_vrmse" in rows[0]:
        tags = ["identity"] + ["".join(c for c, on in zip("SXY", s) if on) for s in SYMMETRY_NAMES[1:]]
        v = np.array([r["member_vrmse"] for r in rows])  # (sims, 8)
        lines += ["", "Per orientation (S = x/y swap, X / Y = flips): mean VRMSE, sims with VRMSE > 0.5, worst sim:", "",
                  "| | " + " | ".join(tags) + " |", "|---|" + "---|" * len(tags),
                  "| mean | " + " | ".join(f"{x:.3f}" for x in v.mean(0)) + " |",
                  "| > 0.5 | " + " | ".join(str(int(x)) for x in (v > 0.5).sum(0)) + " |",
                  "| worst | " + " | ".join(f"{x:.3f}" for x in v.max(0)) + " |"]
        bad = [(r["sim_id"].split("_Ax")[0], tags[j], r["member_vrmse"][j]) for r in rows
               for j in range(len(tags)) if r["member_vrmse"][j] > 0.5]
        lines += ["", "Rollouts with VRMSE > 0.5 (sim, orientation, VRMSE): " +
                  (", ".join(f"{a} {b} {c:.2f}" for a, b, c in sorted(bad, key=lambda t: -t[2])[:30]) or "none")]
    if "grid" in rows[0]:
        lines += ["", "Latent-grid pattern of the error (power on the every-8-pixel spectral lines / their neighbours; "
                      "~1 = none):", "", "| | " + " | ".join(channels) + " |", "|---|" + "---|" * len(channels)]
        for name in [k for k in ("pred", "ensemble", "roundtrip") if k in rows[0]["grid"]]:
            lines.append(f"| {name} | " + " | ".join(f"{x:.2f}" for x in np.mean([r["grid"][name] for r in rows], axis=0)) + " |")
    if "vae_sym" in rows[0]:
        names = ["".join(c for c, on in zip("SXY", s) if on) or "identity" for s in SYMMETRY_NAMES]
        lines += ["", "VAE round trip VRMSE under each symmetry (S = x/y swap, X / Y = flips; shock-frame channels):",
                  "", "| " + " | ".join(names) + " |", "|" + "---|" * len(names),
                  "| " + " | ".join(f"{v:.4f}" for v in np.mean([r["vae_sym"] for r in rows], axis=0)) + " |"]
    return lines


SYMMETRY_NAMES = [(swap, fx, fy) for swap in (False, True) for fx in (False, True) for fy in (False, True)]  # = SHOCK_SYMMETRIES


def matched_frames(pred, truth) -> list[float]:
    """Pace check: for each predicted frame (C, steps, H, W), the true frame (of truth (C, 101, H, W)) it is closest
    to (mean squared error over channels and pixels, clamped), refined to a fraction of a frame by a parabola
    through the minimum and its neighbours. A model that keeps pace gives stride, 2 stride, ...; one that is late
    lags below them."""
    t = truth.clamp(-1, 1)
    out = []
    for k in range(pred.shape[1]):
        err = (pred[:, k:k + 1].clamp(-1, 1) - t).pow(2).mean(dim=(0, 2, 3))  # (101,)
        i = int(err.argmin())
        if 0 < i < len(err) - 1:
            a, b, c = err[i - 1].item(), err[i].item(), err[i + 1].item()
            denom = a - 2 * b + c
            out.append(i + (0.5 * (a - c) / denom if denom > 0 else 0.0))
        else:
            out.append(float(i))
    return out


def pace_lines(rows) -> list[str]:
    """Per Mach number: the mean matched true frame at each step and the fitted frames advanced per step."""
    lines = ["", "## Pace (closest true frame to each predicted frame)", "",
             f"| {active().scalars[0]} | " + " | ".join(str(f) for f in rows[0]["frames"]) + " | frames per step (fit) |",
             "|---|" + "---|" * (len(rows[0]["frames"]) + 1)]
    groups = {}
    for r in rows:
        groups.setdefault(r["scalars"][0], []).append(r["matched"])
    nominal = np.array(rows[0]["frames"], dtype=float)
    for mach, matched in sorted(groups.items()):
        m = np.mean(matched, axis=0)
        slope = np.polyfit(nominal / (nominal[1] - nominal[0]), m, 1)[0]
        lines.append(f"| {mach:g} | " + " | ".join(f"{v:.1f}" for v in m) + f" | {slope:.2f} |")
    return lines


def detail_summary(rows, channels) -> dict:
    """--detail-metrics, mean over sims: per source (single / median / mean) VRMSE, MLW and fine power per channel;
    CRPS of the 8 members per channel and mean."""
    keys = {"single": "scores", "median": "median", "mean": "ensemble"}
    out = {name: {"vrmse": float(np.mean([r[key]["vrmse"] for r in rows])),
                  "mlw": float(np.mean([r[key]["mlw"] for r in rows])),
                  "fine": {c: float(np.mean([r["fine"][name][i] for r in rows])) for i, c in enumerate(channels)}}
           for name, key in keys.items()}
    crps = np.mean([r["crps"] for r in rows], axis=0)
    out["crps"] = {**{c: float(v) for c, v in zip(channels, crps)}, "mean": float(crps.mean())}
    if "lars" in rows[0]:  # mean over sims per channel, then over channels (his lde_mean / shift_mean)
        out["lars"] = {name: {m: {**{c: float(v) for c, v in zip(channels, np.mean([r["lars"][name][m] for r in rows], 0))},
                                  "mean": float(np.mean([r["lars"][name][m] for r in rows]))} for m in ("lde", "shift")}
                       for name in ("single", "median", "mean", "roundtrip")}
    return out


def detail_lines(rows, channels) -> list[str]:
    d = detail_summary(rows, channels)
    shown = [c for c in ("density", "velocityY") if c in channels]
    lines = ["", "## Detail (--detail-metrics)", "",
             "Fine power: power at |k| >= 32 cycles per domain / the truth's (1 = all fine detail, < 1 = smoothed).", "",
             "| | VRMSE | MLW | " + " | ".join(f"fine {c}" for c in shown) + " |", "|---|---|---|" + "---|" * len(shown)]
    for name, label in (("single", "single rollout"), ("median", "8-way per-pixel median"), ("mean", "8-way mean")):
        lines.append(f"| {label} | {d[name]['vrmse']:.4f} | {d[name]['mlw']:.2f} | "
                     + " | ".join(f"{d[name]['fine'][c]:.3f}" for c in shown) + " |")
    lines += ["", "CRPS of the 8 members (normalized units): mean " + f"{d['crps']['mean']:.4f}; "
              + ", ".join(f"{c} {d['crps'][c]:.4f}" for c in channels)]
    if "lars" in d:
        lines += ["", "Lars's detail metrics (eval/lars_metrics.py): LDE (0 = the truth's local detail) and front shift (px).",
                  "", "| | LDE mean | " + " | ".join(f"LDE {c}" for c in channels) + " | front shift mean (px) |",
                  "|---|---|" + "---|" * len(channels) + "---|"]
        for name, label in (("single", "single rollout"), ("median", "8-way per-pixel median"), ("mean", "8-way mean"),
                            ("roundtrip", "VAE round trip")):
            x = d["lars"][name]
            lines.append(f"| {label} | {x['lde']['mean']:.4f} | " + " | ".join(f"{x['lde'][c]:.4f}" for c in channels)
                         + f" | {x['shift']['mean']:.2f} |")
    return lines


def report(out: Path):
    files = sorted(out.glob("scores_shard*.json"))
    rows = [r for f in files for r in json.loads(f.read_text())["rows"]]
    ms = lambda v: f"{np.mean(v):.4f} ± {np.std(v):.4f}"
    scored = rows[0].get("score_frames", SCORE_FRAMES)
    lines = [f"# One-step rollouts on the test set ({len(rows)} sims)", "", f"Checkpoint `{json.loads(files[0].read_text())['ckpt']}`. "
             f"Rolled out from frame 0; frames {', '.join(map(str, scored))}, normalized, clamped; mean ± std over sims.", "",
             "| VRMSE | RMSE | 1-SSIM | MLW |", "|---|---|---|---|",
             "| " + " | ".join(ms([r["scores"][m] for r in rows]) for m in ("vrmse", "rmse", "ssim", "mlw")) + " |", ""]
    groups = {}
    for r in rows:
        groups.setdefault(r["scalars"][0], []).append(r["scores"]["vrmse"])
    lines += [f"- {active().scalars[0]} {k:g}: VRMSE {np.mean(v):.4f} ({len(v)} sims)" for k, v in sorted(groups.items())]
    if "matched" in rows[0]:
        lines += pace_lines(rows)
    if "offset2" in rows[0]:
        lines += extra_lines(rows, list(active().channels))
    if "fine" in rows[0]:
        lines += detail_lines(rows, list(active().channels))
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
