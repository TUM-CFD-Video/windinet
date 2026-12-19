"""Sampler-step check of a one-step model: onestep_eval runs of the same checkpoint with different --sampler-steps
(each with --ensemble-d4 --detail-metrics --dump-sims), compared:

- <out>/sampler_steps.md (+ .json): per number of Euler steps, for (a) the single rollout, (b) the 8-way per-pixel
  median, (c) the 8-way mean: VRMSE, MLW, fine-scale power (|k| >= 32) of density and velocityY relative to the
  truth; and the CRPS of the 8 orientation members;
- <out>/<sim>_frame90_<channel>_zoom.png: frame 90 of a dumped sim, truth | the --show step counts, single rollout and
  8-way median, on the 64 x 64 window with the most fine structure in the truth (eval.panel4._zoom_box), next to the
  full truth frame with that window marked;
- <out>/<sim>_<single|median>_steps.mp4: every channel, truth | the --show step counts, over the rollout.

    python -m magi_finetuning.eval.sampler_steps --runs 4=<dir> 16=<dir> 32=<dir> 64=<dir> --sim mach2_1_5bubbles \\
        --show 4 32 64 --out <dir>
"""
import argparse
import json
from pathlib import Path

import numpy as np

from magi_finetuning.eval import panel4
from magi_finetuning.eval.onestep_eval import detail_summary

KINDS = (("single", "single rollout"), ("median", "8-way per-pixel median"), ("mean", "8-way mean"))
ZOOM_CHANNELS = ("density", "velocityY")


def load_rows(folder: Path) -> list[dict]:
    return [r for f in sorted(folder.glob("scores_shard*.json")) for r in json.loads(f.read_text())["rows"]]


def table(runs: dict, channels: list[str]) -> tuple[list[str], dict]:
    summaries = {n: detail_summary(load_rows(d), channels) for n, d in runs.items()}
    shown = [c for c in ZOOM_CHANNELS if c in channels]
    lines = ["# Sampler steps of the one-step model", "",
             f"Test set, VRMSE / MLW on frames 10..90; fine = power at |k| >= 32 cycles per domain / the truth's "
             f"(1 = all the truth's fine detail, < 1 = smoothed); CRPS of the 8 orientation members (normalized units).",
             "", "| sampler steps | prediction | VRMSE | MLW | " + " | ".join(f"fine {c}" for c in shown) + " | CRPS (8) |",
             "|---|---|---|---|" + "---|" * len(shown) + "---|"]
    for n, d in summaries.items():
        for key, label in KINDS:
            crps = f"{d['crps']['mean']:.4f}" if key == "single" else ""
            lines.append(f"| {n} | {label} | {d[key]['vrmse']:.4f} | {d[key]['mlw']:.2f} | "
                         + " | ".join(f"{d[key]['fine'][c]:.3f}" for c in shown) + f" | {crps} |")
    lines += ["", "CRPS per channel: " + "; ".join(
        f"{n} steps: " + ", ".join(f"{c} {d['crps'][c]:.4f}" for c in channels) for n, d in summaries.items())]
    return lines, summaries


def zoom_panels(dumps: dict, sim: str, out: Path, frame: int = 90) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    first = next(iter(dumps.values()))
    channels = [str(c) for c in first["channels"]]
    t = list(first["frames"]).index(frame)
    written = []
    for ch in [c for c in ZOOM_CHANNELS if c in channels]:
        c = channels.index(ch)
        truth = first["truth"][c, t].astype(np.float32)
        vmin, vmax, cmap = panel4._limits(truth)
        box = panel4._zoom_box(truth)
        cols = 2 + len(dumps)
        fig, axes = plt.subplots(2, cols, figsize=(3.0 * cols, 6.4))
        for r, (kind, label) in enumerate((("single", "single rollout"), ("median", "8-way median"))):
            panel4._show(axes[r, 0], truth, vmin, vmax, cmap)
            axes[r, 0].add_patch(Rectangle((box[0].start, box[1].start), box[0].stop - box[0].start,
                                           box[1].stop - box[1].start, fill=False, edgecolor="white", linewidth=1.5))
            panel4._show(axes[r, 1], truth[box], vmin, vmax, cmap)
            for k, (n, d) in enumerate(dumps.items()):
                panel4._show(axes[r, 2 + k], d[kind][c, t].astype(np.float32)[box], vmin, vmax, cmap)
                if r == 0:
                    axes[r, 2 + k].set_title(f"{n} steps", fontsize=12)
            axes[r, 0].set_ylabel(label, fontsize=12)
        axes[0, 0].set_title("truth (full frame)", fontsize=12)
        axes[0, 1].set_title("truth (zoom)", fontsize=12)
        fig.suptitle(f"{str(first['sim_id']).split('_Ax')[0]}, {ch}, frame {frame}: zoom on the 64 x 64 window with "
                     f"the finest truth structure", fontsize=12)
        fig.tight_layout()
        path = out / f"{sim}_frame{frame}_{ch}_zoom.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        written.append(path)
    return written


def videos(dumps: dict, sim: str, out: Path) -> list[Path]:
    first = next(iter(dumps.values()))
    channels = [str(c) for c in first["channels"]]
    frames = [int(f) for f in first["frames"]]
    written = []
    for kind, label in (("single", "single rollout"), ("median", "8-way median")):
        data = {"truth": first["truth"].astype(np.float32)}
        labels = {"truth": "truth"}
        for n, d in dumps.items():
            data[f"s{n}"] = d[kind].astype(np.float32)
            labels[f"s{n}"] = f"{n} steps"
        panel4.SOURCES, panel4.LABELS = tuple(data), {**panel4.LABELS, **labels}  # write_video reads these
        path = out / f"{sim}_{kind}_steps.mp4"
        panel4.write_video(data, frames, channels, f"{str(first['sim_id']).split('_Ax')[0]}, {label}", path)
        written.append(path)
    return written


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, help="STEPS=<onestep_eval --out folder>")
    p.add_argument("--sim", required=True, help="the NAME of a --dump-sims sim")
    p.add_argument("--show", nargs="+", type=int, default=[4, 32, 64], help="step counts in the panels and videos")
    p.add_argument("--out", required=True)
    args = p.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {int(e.split("=")[0]): Path(e.split("=", 1)[1]) for e in args.runs}
    channels = [str(c) for c in np.load(runs[min(runs)] / "dumps" / f"{args.sim}.npz")["channels"]]
    lines, summaries = table(dict(sorted(runs.items())), channels)
    (out / "sampler_steps.md").write_text("\n".join(lines) + "\n")
    (out / "sampler_steps.json").write_text(json.dumps(summaries, indent=1))
    print("\n".join(lines))
    dumps = {n: dict(np.load(runs[n] / "dumps" / f"{args.sim}.npz")) for n in args.show}
    for path in zoom_panels(dumps, args.sim, out) + videos(dumps, args.sim, out):
        print("wrote", path)


if __name__ == "__main__":
    main()
