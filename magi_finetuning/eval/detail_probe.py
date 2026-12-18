"""One frame of one sim, every way we can make it, on the window with the finest truth structure (eval/panel4._zoom_box,
the same window as the VAE round-trip plot):
    truth | VAE 1x round trip | teacher forced (true frame f - stride -> f) with 4 / 32 / 64 sampler steps |
    teacher forced, 32 steps + autoguidance (--guide-ckpt, an earlier checkpoint) | 9-step rollout, identity | the
    same, orientation S (x/y swapped, mapped back)
plus radial spectra, the error and fine-scale power (k >= 32) relative to the truth per panel.

    MAGI_DATASET=srba python -m magi_finetuning.eval.detail_probe --ckpt <full_best.safetensors> \
        --guide-ckpt <earlier full_*.safetensors> --out <dir> [--sim ID] [--frame 90]
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from magi_finetuning.datasets import active
from magi_finetuning.eval.panel4 import _limits, _zoom_box, radial_spectrum

SIM = ("281_Mas2.10_sb5_Ax0.0042_Ay0.0281_Ar0.0031_Bx0.0075_By0.0123_Br0.0031_Cx0.0110_Cy0.0230_Cr0.0031_Dx0.0113_"
       "Dy0.0315_Dr0.0031_Ex0.0138_Ey0.0079_Er0.0031")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--guide-ckpt", default=None, help="autoguidance: a weaker checkpoint with the same conditioning")
    p.add_argument("--guidance", type=float, nargs="*", default=[1.5, 2.0])
    p.add_argument("--steps", type=int, nargs="*", default=[4, 32, 64])
    p.add_argument("--sim", default=SIM)
    p.add_argument("--frame", type=int, default=90)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    from magi_finetuning.data import Normalization
    from magi_finetuning.datasets import shock_direction, shock_transform
    from magi_finetuning.dit import load_trained_dit
    from magi_finetuning.onestep import rollout
    from magi_finetuning.train.train_onestep import encode_frames
    from magi_finetuning.utils.runtime import init_magi_parallel_state
    from magi_finetuning.vae import load_vae

    run = yaml.safe_load((Path(args.ckpt).parent / "args.yaml").read_text())
    spec, stride, frame = active(), run["stride"], args.frame
    scalar_spec = (run["scalar_names"], run["scalar_ranges"], run.get("time_features", 0))
    torch.cuda.set_device(0)
    init_magi_parallel_state()
    model, magi_config, _ = load_trained_dit(args.ckpt, scalar_spec, run.get("arch"))
    guide = None
    if args.guide_ckpt:
        guide_run = yaml.safe_load((Path(args.guide_ckpt).parent / "args.yaml").read_text())
        if guide_run["scalar_names"] != run["scalar_names"] or guide_run["vae_ckpt"] != run["vae_ckpt"]:
            raise ValueError("--guide-ckpt: needs the same conditioning and VAE as --ckpt")
        guide, _, _ = load_trained_dit(args.guide_ckpt, scalar_spec, run.get("arch"))
    vae = load_vae(run["vae_ckpt"])
    normalization = Normalization.of_vae_checkpoint(run["vae_ckpt"])
    scale, clean_t = magi_config.runtime_config.scale_factor, magi_config.runtime_config.clean_t
    perp = spec.channels.index("velocityY")
    has_direction = "shock_dx" in run["scalar_names"]

    dataset = spec.reader(spec.test_h5, spec.num_frames)
    sample = dataset[dataset.ids.index(args.sim)]
    truth = normalization.apply(torch.stack([sample[c] for c in spec.channels])[None].cuda().float())  # (1,C,T,X,Y)

    def decode(z):  # (K, 16, 1, h, w) scaled -> (K, C, X, Y)
        with torch.no_grad():
            return vae.decoder((z / scale).bfloat16())[:, :, 0].float()

    def scalars(symmetry):
        return torch.tensor([spec.conditioning(args.sim) + (shock_direction(symmetry) if has_direction else [])],
                            device="cuda")

    identity, swap = (False, False, False), (True, False, False)
    panels = {"truth": truth[0, :, frame]}
    panels["VAE 1x round trip"] = decode(encode_frames(vae, truth, [frame], scale))[0]
    start = encode_frames(vae, truth, [frame - stride], scale)  # (1, 16, 1, h, w): the TRUE previous frame
    for num_steps in args.steps:
        torch.manual_seed(0)
        z = rollout(model, start, scalars(identity), 1, stride, num_steps=num_steps, shift=5.0, clean_t=clean_t)
        panels[f"teacher forced, {num_steps} steps"] = decode(z)[0]
    if guide is not None:
        for w in args.guidance:
            torch.manual_seed(0)
            z = rollout(model, start, scalars(identity), 1, stride, num_steps=32, shift=5.0, clean_t=clean_t,
                        guide=guide, guidance=w)
            panels[f"teacher forced, 32 steps, autoguidance {w:g}"] = decode(z)[0]
    k = frame // stride  # autoregressive steps from frame 0
    for name, sym in (("identity", identity), ("orientation S", swap)):
        frame0 = shock_transform(truth[:, :, :1], sym, perp)
        torch.manual_seed(42)
        z = rollout(model, encode_frames(vae, frame0, [0], scale), scalars(sym), k, stride, num_steps=4, shift=5.0,
                    clean_t=clean_t)  # (1, 16, k, h, w)
        last = decode(z[:, :, -1:])  # (1, C, X, Y)
        back = shock_transform(last[:, :, None], sym, perp, inverse=True)[:, :, 0]
        panels[f"{k}-step rollout (4 steps each), {name}"] = back[0]

    data = {name: f.clamp(-1.5, 1.5).cpu().numpy() for name, f in panels.items()}
    np.savez_compressed(out / "probe.npz", **{n.replace(",", "").replace(" ", "_"): v for n, v in data.items()})
    metrics = {}
    for c, ch in enumerate(spec.channels):
        t = data["truth"][c]
        st = radial_spectrum(t)
        metrics[ch] = {n: {"rel_rmse": float(np.sqrt(((v[c] - t) ** 2).mean()) / t.std()),
                           "mid_power_8-32": float(radial_spectrum(v[c])[8:32].sum() / st[8:32].sum()),
                           "fine_power_k>=32": float(radial_spectrum(v[c])[32:].sum() / st[32:].sum())}
                       for n, v in data.items() if n != "truth"}
    (out / "probe.json").write_text(json.dumps({"ckpt": args.ckpt, "guide": args.guide_ckpt, "sim": args.sim,
                                                "frame": frame, "metrics": metrics}, indent=1))
    plot(data, list(spec.channels), metrics, out, f"{args.sim.split('_Ax')[0]}, frame {frame}, "
                                                 f"{Path(args.ckpt).parent.name}")
    for ch, m in metrics.items():
        print(ch, {n: (round(v["rel_rmse"], 3), round(v["fine_power_k>=32"], 2)) for n, v in m.items()}, flush=True)


def plot(data, channels, metrics, out: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = list(data)
    for zoom in (True, False):
        fig, axes = plt.subplots(len(channels), len(names) + 1, figsize=(2.9 * len(names) + 3.6, 3.1 * len(channels)),
                                 squeeze=False, gridspec_kw={"width_ratios": [1] * len(names) + [1.3]})
        for r, ch in enumerate(channels):
            t = data["truth"][r]
            vmin, vmax, cmap = _limits(t)
            box = _zoom_box(t) if zoom else (slice(None), slice(None))
            for j, n in enumerate(names):
                ax = axes[r, j]
                ax.imshow(data[n][r][box].T, origin="lower", vmin=vmin, vmax=vmax, cmap=cmap, interpolation="nearest")
                ax.set_xticks([])
                ax.set_yticks([])
                label = n if n == "truth" else \
                    f"{n}\nerr {metrics[ch][n]['rel_rmse']:.3f}, fine {metrics[ch][n]['fine_power_k>=32']:.2f}"
                ax.set_title(label, fontsize=7)
            axes[r, 0].set_ylabel(ch + (f"\nx {box[0].start}-{box[0].stop}, y {box[1].start}-{box[1].stop}"
                                        if zoom else ""))
            ax = axes[r, -1]
            for n in names:
                s = radial_spectrum(data[n][r])
                ax.loglog(np.arange(1, len(s)), s[1:], label=n, lw=1.6 if n == "truth" else 0.9,
                          color="black" if n == "truth" else None)
            ax.axvline(32, color="gray", ls=":", lw=0.8)
            ax.set_xlim(1, 181)
            ax.tick_params(labelsize=6)
            if r == 0:
                ax.legend(fontsize=5)
                ax.set_title("radial power spectrum", fontsize=9)
        fig.suptitle(f"{title}{'  (zoom: the window with the finest truth structure, per channel)' if zoom else ''}"
                     "\nerr = RMSE / truth std of the full frame; fine = power at k >= 32 / truth's", fontsize=10)
        fig.tight_layout()
        fig.savefig(out / f"probe{'_zoom' if zoom else ''}.png", dpi=100)
        plt.close(fig)


if __name__ == "__main__":
    main()
