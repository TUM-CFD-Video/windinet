"""Euler multi-quadrant against 2D_SRBA_OOOO, side by side: a figure of a few sims over time and numbers on how
each dataset moves (CPU only, reads a handful of sims).

Both are shown with x to the right and y upward: both readers give (x, y), so both are transposed for imshow.

python -m magi_finetuning.eval.dataset_compare --out <dir>
"""
import argparse
import os

import numpy as np

from magi_finetuning.datasets import DATASETS

FRAMES = (0, 10, 25, 50, 75, 100)
EULER_SIMS = ("0000_gamma1.1299999952", "0456_gamma1.7599999905")


def srba_sims(ids, count):
    """The first sim of each wanted (Mach, bubble count)."""
    from magi_finetuning.datasets import srba_bubbles, srba_mach

    return [next(i for i in ids if srba_mach(i) == m and srba_bubbles(i) == b) for m, b in count]


def normalized(spec, stats, sample, name, log):
    x = sample[name].numpy().astype(np.float64)
    key = name
    if log:
        x, key = np.log(x), f"log_{name}"
    s = stats[key]
    return (x - s["mean"]) / (5 * s["std"])  # the pipeline's scale before the clamp to [-1, 1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)

    import matplotlib
    import yaml

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    euler, srba = DATASETS["euler"], DATASETS["srba"]
    e_stats = yaml.safe_load(open(euler.stats_file))["data_normalization_stats"]
    s_stats = yaml.safe_load(open(srba.stats_file))["data_normalization_stats"]
    e_data, s_data = euler.reader(euler.test_h5, 101), srba.reader(srba.train_h5, 101)
    s_ids = srba_sims(s_data.ids, ((1.3, 1), (1.7, 3), (2.1, 5)))

    rows = []  # (label, frames (T, H, W) for display, normalized dict of channels)
    for sid in EULER_SIMS:
        sample = e_data[e_data.ids.index(sid)]
        norm = {c: normalized(euler, e_stats, sample, c, False).transpose(0, 2, 1) for c in euler.channels}
        rows.append((f"Euler {sid.split('_')[0]}, gamma {float(sid.split('gamma')[1]):.2f}", norm, "euler"))
    for sid in s_ids:
        sample = s_data[s_data.ids.index(sid)]
        norm = {c: normalized(srba, s_stats, sample, c, c == "density").transpose(0, 2, 1) for c in srba.channels}
        rows.append((f"SRBA Mach {sid.split('_Mas')[1].split('_')[0][:3]}, {sid.split('_sb')[1].split('_')[0]} bubble(s)",
                     norm, "srba"))

    # --- figure: density (log for SRBA) and pressure, frames over time
    ink, surface = "#0b0b0b", "#fcfcfb"
    plt.rcParams.update({"font.size": 12, "text.color": ink, "figure.facecolor": surface,
                         "savefig.facecolor": surface})
    for channel_label, pick in (("density", lambda r: r[1]["density"]), ("pressure", lambda r: r[1]["pressure"]),
                                ("velocity along x", lambda r: r[1]["momentum_x" if r[2] == "euler" else "velocityX"])):
        fig, axes = plt.subplots(len(rows), len(FRAMES), figsize=(2.6 * len(FRAMES), 2.75 * len(rows)),
                                 squeeze=False)
        for i, row in enumerate(rows):
            field = pick(row)
            vmin, vmax = float(np.clip(field, -1, 1).min()), float(np.clip(field, -1, 1).max())
            for j, t in enumerate(FRAMES):
                ax = axes[i, j]
                ax.imshow(np.clip(field[t], -1, 1), origin="lower", cmap="viridis", vmin=vmin, vmax=vmax,
                          interpolation="nearest")
                ax.set_xticks([]), ax.set_yticks([])
                if i == 0:
                    ax.set_title(f"frame {t}")
                if j == 0:
                    ax.set_ylabel(row[0], fontsize=11)
        what = {"density": "density (SRBA: log density)", "pressure": "pressure",
                "velocity along x": "x momentum (Euler) / velocityX (SRBA)"}[channel_label]
        fig.suptitle(f"{what}, normalized (x - mean) / (5 std), colour range per row, x right, y up", y=0.995)
        fig.tight_layout()
        path = f"{args.out}/compare_{channel_label.replace(' ', '_')}.png"
        fig.savefig(path, dpi=110)
        plt.close(fig)
        print("saved", path)

    # --- numbers
    print("\nper sim: share of pixels outside [-1, 1] (clipped), typical spread, how fast and where it moves")
    for label, norm, kind in rows:
        stack = np.stack([norm[c] for c in norm])  # (4, T, H, W)
        clipped = {c: float((np.abs(norm[c]) > 1).mean()) for c in norm}
        spread = {c: float(norm[c][1:].std()) for c in norm}
        step = np.abs(np.diff(stack, axis=1)).mean(axis=(0, 2, 3))  # mean |frame t+1 - frame t|, per t
        moved = (np.abs(stack - stack[:, :1]).max(axis=0) > 0.01).mean(axis=(1, 2))  # share of pixels changed vs frame 0
        print(f"{label}\n  clipped {({k: round(v * 100, 2) for k, v in clipped.items()})} %"
              f"\n  spread (std, frames 1..100) {({k: round(v, 3) for k, v in spread.items()})}"
              f"\n  mean |change| per frame: t=1 {step[0]:.4f}, t=10 {step[9]:.4f}, t=50 {step[49]:.4f}, t=99 {step[98]:.4f}"
              f"\n  share of pixels changed from frame 0: frame 5 {moved[5]:.2f}, 10 {moved[10]:.2f}, 25 {moved[25]:.2f},"
              f" 50 {moved[50]:.2f}, 100 {moved[100]:.2f}")
        if kind == "srba":
            p = norm["pressure"]
            front = [int(np.nonzero((p[t] - p[0]).max(axis=0) > 0.02)[0].max()) if (p[t] - p[0]).max() > 0.02 else -1
                     for t in range(101)]
            print(f"  shock front column (x index, 0..255): " + ", ".join(f"f{t}:{front[t]}" for t in (5, 10, 20, 40, 60, 80, 100)))


if __name__ == "__main__":
    main()
