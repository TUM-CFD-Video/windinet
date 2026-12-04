"""Figure: one sim and frame, density, for two checkpoints: truth, one sample, mean / median of the 8 symmetry
rollouts and the frequency split (sampling_sweep.graft), full frame plus an enlarged box.

Reads the 8 rollouts that sampling_sweep.py --test-variants d4,sharp saves for its video sims
(<run>/fields/<sim>_8_symmetries.pt; member 0 is the stored orientation, i.e. the usual one sample).
Shown as the videos show it: x to the right, y upward (the arrays are stored (x, y)). CPU only.

python -m magi_finetuning.eval.symmetry_figure --runs "+10k model=<run dir>" "+6000 on 8 orientations=<run dir>" \
    --sim 0456_gamma1.7599999905 --frame 90 --box 90 110 96 --out figure.png
"""
import argparse

import numpy as np
import torch

from magi_finetuning.data import Normalization
from magi_finetuning.eval.latent_sensitivity import VAES
from magi_finetuning.eval.sampling_sweep import CHANNEL_NAMES, graft, medoid
from magi_finetuning.settings import TEST_DATA

COLUMNS = (("one_sample", "one sample"), ("mean", "mean of 8"), ("median", "median of 8"),
           ("split3", "frequency split (3 px, near edges)"))


def variants(path, frame: int) -> dict:
    """Density of every variant at one frame (normalized), from the saved 8 rollouts. The closest member and the
    edge mask are chosen on all frames, as in sampling_sweep, so the split is the one that was scored."""
    stack = torch.load(path, map_location="cpu")  # (8, 1, 4, T, X, Y), float16
    mean_all = stack.float().mean(dim=0)
    closest = (stack.float() - mean_all).pow(2).flatten(1).sum(dim=1).argmin().item()
    members = stack[:, :, :, frame - 1:frame].float()
    mean = members.mean(dim=0)
    ordered = members.sort(dim=0).values
    split = graft(mean, members[closest], 3.0, 0.9)  # the edge quantile is per frame, so one frame is exact
    pick = lambda x: x[0, 0, 0].numpy()
    return {"one_sample": pick(members[0]), "mean": pick(mean), "median": pick((ordered[3] + ordered[4]) / 2),
            "split3": pick(split), "medoid": pick(medoid(members, mean))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--runs", nargs="+", required=True, metavar="LABEL=RUN_DIR")
    p.add_argument("--sim", default="0456_gamma1.7599999905")
    p.add_argument("--frame", type=int, default=90)
    p.add_argument("--box", type=int, nargs=3, default=(75, 95, 128), metavar=("X0", "Y0", "SIZE"))
    p.add_argument("--medoid", action="store_true", help="also the per-pixel medoid of the 8")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    from windinet.training.shockwave_data import ShockWaveDataset, parse_gamma

    torch.set_num_threads(8)
    dataset = ShockWaveDataset(TEST_DATA, num_sim_frames=101)
    sample = dataset[dataset.ids.index(args.sim)]
    physical = torch.stack([sample[name] for name in CHANNEL_NAMES], dim=0)[None].float()
    truth = Normalization.of_vae_checkpoint(str(VAES["F3"])).apply(physical)[0, 0, args.frame].numpy()
    runs = [(entry.split("=", 1)[0], variants(f"{entry.split('=', 1)[1]}/fields/{args.sim}_8_symmetries.pt", args.frame))
            for entry in args.runs]

    x0, y0, size = args.box
    if 512 % size:
        raise ValueError("--box SIZE should divide 512 (e.g. 64 or 128) so the enlargement is an integer factor")
    columns = COLUMNS + ((("medoid", "per-pixel medoid"),) if args.medoid else ())
    ink, surface = "#0b0b0b", "#fcfcfb"
    plt.rcParams.update({"font.size": 15, "text.color": ink, "figure.facecolor": surface,
                         "savefig.facecolor": surface})
    # every panel exactly PANEL x PANEL pixels: the 256 px fields at 2x, the box at 512 / size, nearest neighbour,
    # so no pixel is resampled by a non-integer factor
    panel, gap, left, title, top = 512, 16, 90, 64, 70
    cols, rows = 1 + len(columns), 2 * len(runs)
    width, height = left + cols * (panel + gap), top + rows * (panel + title)
    dpi = 100
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    vmin, vmax = float(truth.min()), float(truth.max())

    def axis_at(row, col):
        x = left + col * (panel + gap)
        y = height - top - (row + 1) * (panel + title) + 0
        return fig.add_axes((x / width, y / height, panel / width, panel / height))

    def show(axis, field, heading=None, box=False, zoom=False):
        image = field[x0:x0 + size, y0:y0 + size] if zoom else field
        axis.imshow(image.T, origin="lower", cmap="viridis", vmin=vmin, vmax=vmax, interpolation="nearest",
                    aspect="auto")
        if box:
            axis.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), size, size, fill=False, edgecolor="white", linewidth=1.5))
        if heading:
            axis.set_title(heading, fontsize=15, color=ink, linespacing=1.25)
        axis.set_xticks([]), axis.set_yticks([])
        for spine in axis.spines.values():
            spine.set_visible(False)

    for r, (label, fields) in enumerate(runs):
        full, zoom = [axis_at(2 * r, c) for c in range(cols)], [axis_at(2 * r + 1, c) for c in range(cols)]
        show(full[0], truth, "truth", box=True)
        show(zoom[0], truth, zoom=True)
        full[0].set_ylabel(f"{label}: frame {args.frame}", fontsize=16, color=ink)
        zoom[0].set_ylabel(f"{label}: white box, {512 // size}x", fontsize=16, color=ink)
        for c, (name, heading) in enumerate(columns, 1):
            rms = float(np.sqrt(np.mean((fields[name] - truth) ** 2)))
            show(full[c], fields[name], f"{heading}\nRMS error {rms:.4f}", box=True)
            show(zoom[c], fields[name], zoom=True)
    fig.suptitle(f"Sim {args.sim.split('_')[0]} (gamma {parse_gamma(args.sim):.2f}), density at frame {args.frame}, "
                 "normalized units", fontsize=19, color=ink, y=1 - 18 / height)
    fig.savefig(args.out, dpi=dpi)
    print("saved", args.out)
    for label, fields in runs:
        print(label, {name: round(float(np.sqrt(np.mean((f - truth) ** 2))), 4) for name, f in fields.items()})


if __name__ == "__main__":
    main()
