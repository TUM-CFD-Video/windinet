"""Inference time of a one-step SRBA model on one GPU. One sample = frame 0 of a test simulation rolled out to the last
frame (stride 10: 9 model calls, frames 10..90), split into its three parts: encoding frame 0 (VAE encoder), the model
calls (the DiT, `sampler_steps` each), and decoding the predicted frames (VAE decoder, one sample's frames at a time, as
in onestep_eval). Batch N = N rollouts at once (8 = the 8-orientation ensemble in one batch). Each case runs once to
warm up, then --repeats times; the median is reported, with torch.cuda.synchronize() around every part.
Usage: python -m magi_finetuning.eval.time_inference --ckpt <run>/full_best.safetensors --label 118M \
           --sampler-steps 4 16 32 64 --batch 1 8 --out <dir>/times_118M.json"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from magi_finetuning.datasets import active


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--label", required=True, help="name of the model in the output")
    p.add_argument("--stride", type=int, default=None, help="default: the model's own (Δt models: any trained stride)")
    p.add_argument("--sampler-steps", nargs="+", type=int, default=[4])
    p.add_argument("--batch", nargs="+", type=int, default=[1, 8])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--sim", default="281_Mas2.10_sb5", help="test simulation whose frame 0 starts every rollout")
    p.add_argument("--out", required=True, help="JSON file (a list of cases)")
    args = p.parse_args()

    from magi_finetuning.data import Normalization
    from magi_finetuning.dit import load_trained_dit
    from magi_finetuning.onestep import rollout
    from magi_finetuning.train.train_onestep import encode_frames
    from magi_finetuning.utils.runtime import init_magi_parallel_state
    from magi_finetuning.vae import load_vae

    run = yaml.safe_load((Path(args.ckpt).parent / "args.yaml").read_text())
    spec, stride = active(), args.stride or run["stride"]
    history = run.get("history", 1)
    has_dt = "dt" in run["scalar_names"]
    if stride != run["stride"] and not has_dt:
        raise ValueError(f"--stride {stride}: the model was trained for stride {run['stride']} only (no dt input)")
    torch.cuda.set_device(0)
    init_magi_parallel_state()
    model, magi_config, _ = load_trained_dit(args.ckpt, (run["scalar_names"], run["scalar_ranges"],
                                                         run.get("time_features", 0)), run.get("arch"))
    vae = load_vae(run["vae_ckpt"])
    normalization = Normalization.of_vae_checkpoint(run["vae_ckpt"])
    scale, clean_t = magi_config.runtime_config.scale_factor, magi_config.runtime_config.clean_t
    params = sum(q.numel() for q in model.parameters())

    dataset = spec.reader(spec.test_h5, spec.num_frames)
    index = next(i for i in range(len(dataset)) if dataset.ids[i].startswith(args.sim))
    sample = dataset[index]
    truth = normalization.apply(torch.stack([sample[c] for c in spec.channels])[None, :, :1].cuda().float())
    conditioning = spec.conditioning(sample["id"]) + ([1.0, 0.0] if "shock_dx" in run["scalar_names"] else []) \
        + ([float(stride)] if has_dt else [])
    steps = (spec.num_frames - 1) // stride

    def timed(fn):
        torch.cuda.synchronize()
        t = time.perf_counter()
        result = fn()
        torch.cuda.synchronize()
        return result, time.perf_counter() - t

    def once(n, sampler_steps):
        scalars = torch.tensor([conditioning] * n, device="cuda")
        start, t_enc = timed(lambda: encode_frames(vae, truth, [0] * n, scale))  # (n, 16, 1, h, w)
        z, t_dit = timed(lambda: rollout(model, start, scalars, steps, stride, num_steps=sampler_steps, shift=5.0,
                                         clean_t=clean_t, time_scalar="frame" in run["scalar_names"], history=history))
        _, t_dec = timed(lambda: [vae.decoder((z[k] / scale).transpose(0, 1)[:, :, None].bfloat16()) for k in range(n)])
        return t_enc, t_dit, t_dec

    cases = []
    with torch.no_grad():
        for sampler_steps in args.sampler_steps:
            for n in args.batch:
                torch.cuda.reset_peak_memory_stats()
                once(n, sampler_steps)  # warm-up
                t_enc, t_dit, t_dec = np.median([once(n, sampler_steps) for _ in range(args.repeats)], axis=0)
                case = {"label": args.label, "params_m": round(params / 1e6, 1), "stride": stride, "history": history,
                        "model_calls": steps, "sampler_steps": sampler_steps, "batch": n,
                        "encode_s": t_enc, "model_s": t_dit, "decode_s": t_dec, "total_s": t_enc + t_dit + t_dec,
                        "per_sample_s": (t_enc + t_dit + t_dec) / n, "model_per_call_ms": 1000 * t_dit / steps,
                        "peak_gb": torch.cuda.max_memory_allocated() / 1e9, "gpu": torch.cuda.get_device_name(),
                        "repeats": args.repeats}
                cases.append(case)
                print(f"{args.label}: {sampler_steps} sampler steps, batch {n}: encode {t_enc:.3f} s, model "
                      f"{t_dit:.3f} s ({steps} calls), decode {t_dec:.3f} s, total {case['total_s']:.3f} s, "
                      f"{case['per_sample_s']:.3f} s per sample, peak {case['peak_gb']:.1f} GB", flush=True)
                Path(args.out).write_text(json.dumps(cases, indent=1))


if __name__ == "__main__":
    main()
