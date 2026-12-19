"""Where does fine detail die? Truth | VAE round trip | teacher-forced step (64 / 4 sampler steps) | autoregressive
rollout | 8-way ensemble mean, side by side (the sources present in the npz).

Written by onestep_eval --panel-sims for one sim (normalized fields, frames stride, 2 stride, ...):
- <stem>_<channel>.png: three frames x the 4 sources, plus each frame's radial power spectrum (the 4 sources);
- <stem>_<channel>_zoom.png: the same on a 64 x 64 crop where the truth has the most fine structure;
- <stem>_all_channels.png: one frame, every channel;
- <stem>.mp4: every channel x the 4 sources over the rollout;
- <stem>_spectra.json: per channel and source, the power in three wavenumber bands relative to the truth, averaged
  over the scored frames (1 = all the truth's detail, < 1 = detail lost, > 1 = noise added).
Reading: detail already gone in the round trip -> the VAE (decoder); kept there but gone in the single rollout -> the
DiT / sampler; kept in the single rollout but gone in the mean -> the averaging.

    python -m magi_finetuning.eval.panel4 <npz from onestep_eval --panel-sims>   (re-plots an existing npz)
"""
import json
import sys
from pathlib import Path

import numpy as np

ALL_SOURCES = ("truth", "roundtrip", "forced64", "forced4", "single", "ensemble")  # those in the npz are shown
LABELS = {"truth": "truth", "roundtrip": "VAE round trip", "forced64": "teacher forced, 64 steps",
          "forced4": "teacher forced, 4 steps", "single": "9-step rollout", "ensemble": "8-way mean"}
COLORS = {"truth": "black", "roundtrip": "tab:blue", "forced64": "tab:purple", "forced4": "tab:red",
          "single": "tab:orange", "ensemble": "tab:green"}
SOURCES = ALL_SOURCES
BANDS = {"coarse k<8": (1, 8), "mid 8<=k<32": (8, 32), "fine k>=32": (32, 10_000)}  # cycles per domain
SHOWN = (30, 60, 90)


def radial_spectrum(field: np.ndarray) -> np.ndarray:
    """Power per integer wavenumber |k| (cycles per domain) of a 2D field, mean removed."""
    f = field - field.mean()
    power = np.abs(np.fft.fft2(f)) ** 2
    kx, ky = (np.fft.fftfreq(n) * n for n in f.shape)
    k = np.rint(np.hypot(*np.meshgrid(kx, ky, indexing="ij"))).astype(int)
    return np.bincount(k.ravel(), power.ravel())


def band_ratios(data: dict, channel: int, frame_idx: list[int]) -> dict:
    """{source: {band: power / truth's power}}, the power summed over the band and over the frames."""
    out = {}
    for src in SOURCES[1:]:
        out[src] = {}
        for band, (lo, hi) in BANDS.items():
            num = den = 0.0
            for t in frame_idx:
                s_src, s_true = radial_spectrum(data[src][channel, t]), radial_spectrum(data["truth"][channel, t])
                num += s_src[lo:hi].sum()
                den += s_true[lo:hi].sum()
            out[src][band] = float(num / den)
    return out


def _limits(truth: np.ndarray):
    lo, hi = np.percentile(truth, [0.5, 99.5])
    if lo < 0 < hi:  # signed field (velocity): symmetric
        m = max(-lo, hi)
        return -m, m, "RdBu_r"
    return lo, hi, "viridis"


def _zoom_box(truth_frame: np.ndarray, size: int = 64):
    """The size x size window with the most gradient energy (the finest structure) of a frame."""
    gx, gy = np.gradient(truth_frame)
    energy = gx ** 2 + gy ** 2
    c = np.cumsum(np.cumsum(np.pad(energy, ((1, 0), (1, 0))), 0), 1)
    win = c[size:, size:] - c[:-size, size:] - c[size:, :-size] + c[:-size, :-size]
    i, j = np.unravel_index(np.argmax(win), win.shape)
    return slice(i, i + size), slice(j, j + size)


def _show(ax, field, vmin, vmax, cmap):
    # fields are (x, y), x the shock's direction: show x to the right, y up
    ax.imshow(field.T, origin="lower", vmin=vmin, vmax=vmax, cmap=cmap, interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])


def write_panels(npz_path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    global SOURCES
    npz = np.load(npz_path, allow_pickle=False)
    SOURCES = tuple(s for s in ALL_SOURCES if s in npz.files)
    data = {s: npz[s].astype(np.float32) for s in SOURCES}  # (C, T, X, Y) normalized
    frames, channels = list(npz["frames"]), [str(c) for c in npz["channels"]]
    title = str(npz["title"])
    stem = npz_path.with_suffix("")
    shown = [frames.index(f) for f in SHOWN if f in frames]
    scored = [frames.index(f) for f in frames if 10 <= f <= 90]

    spectra = {ch: band_ratios(data, c, scored) for c, ch in enumerate(channels)}
    (stem.parent / f"{stem.name}_spectra.json").write_text(json.dumps(spectra, indent=1))

    for c, ch in enumerate(channels):
        vmin, vmax, cmap = _limits(data["truth"][c, scored])
        for zoom in (False, True):
            n = len(SOURCES)
            fig, axes = plt.subplots(len(shown), n + 1, figsize=(3.4 * n + 4.3, 3.4 * len(shown)), squeeze=False,
                                     gridspec_kw={"width_ratios": [1] * n + [1.25]})
            for r, t in enumerate(shown):
                box = _zoom_box(data["truth"][c, t]) if zoom else (slice(None), slice(None))
                for col, src in enumerate(SOURCES):
                    _show(axes[r, col], data[src][c, t][box], vmin, vmax, cmap)
                    if r == 0:
                        axes[r, col].set_title(LABELS[src], fontsize=11)
                axes[r, 0].set_ylabel(f"frame {frames[t]}" + (f"\nx {box[0].start}-{box[0].stop}, "
                                                                f"y {box[1].start}-{box[1].stop}" if zoom else ""))
                ax = axes[r, n]
                for src in SOURCES:
                    s = radial_spectrum(data[src][c, t])
                    ax.loglog(np.arange(1, len(s)), s[1:], label=LABELS[src], lw=1.6 if src == "truth" else 1.1,
                              color=COLORS[src])
                ax.axvline(32, color="gray", ls=":", lw=0.8)
                ax.set_xlim(1, 181)
                ax.set_xlabel("wavenumber k (cycles / domain)", fontsize=8)
                ax.tick_params(labelsize=7)
                if r == 0:
                    ax.set_title("radial power spectrum", fontsize=11)
                    ax.legend(fontsize=7)
            fine = spectra[ch]
            fig.suptitle(f"{title}  {ch}{' (zoom: the window with the finest truth structure)' if zoom else ''}\n"
                         "fine-scale power (k >= 32) / truth, frames 10-90: " +
                         ", ".join(f"{LABELS[s]} {fine[s]['fine k>=32']:.2f}" for s in SOURCES[1:]), fontsize=11)
            fig.tight_layout()
            fig.savefig(stem.parent / f"{stem.name}_{ch}{'_zoom' if zoom else ''}.png", dpi=110)
            plt.close(fig)

    t = shown[len(shown) // 2] if shown else scored[-1]
    fig, axes = plt.subplots(len(channels), len(SOURCES), figsize=(3.3 * len(SOURCES), 3.3 * len(channels)),
                             squeeze=False)
    for c, ch in enumerate(channels):
        vmin, vmax, cmap = _limits(data["truth"][c, scored])
        for col, src in enumerate(SOURCES):
            _show(axes[c, col], data[src][c, t], vmin, vmax, cmap)
            if c == 0:
                axes[c, col].set_title(LABELS[src], fontsize=11)
        axes[c, 0].set_ylabel(ch)
    fig.suptitle(f"{title}, frame {frames[t]}", fontsize=11)
    fig.tight_layout()
    fig.savefig(stem.parent / f"{stem.name}_all_channels.png", dpi=100)
    plt.close(fig)
    write_video(data, frames, channels, title, stem.parent / f"{stem.name}.mp4")
    return spectra


def write_video(data, frames, channels, title, path: Path, fps: float = 3.0):
    import imageio_ffmpeg
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(len(channels), len(SOURCES), figsize=(3.1 * len(SOURCES), 3.1 * len(channels)),
                             squeeze=False)
    images = []
    scored = [i for i, f in enumerate(frames) if 10 <= f <= 90] or list(range(len(frames)))
    for c, ch in enumerate(channels):
        vmin, vmax, cmap = _limits(data["truth"][c, scored])
        row = []
        for col, src in enumerate(SOURCES):
            ax = axes[c, col]
            row.append(ax.imshow(data[src][c, 0].T, origin="lower", vmin=vmin, vmax=vmax, cmap=cmap,
                                 interpolation="nearest"))
            ax.set_xticks([])
            ax.set_yticks([])
            if c == 0:
                ax.set_title(LABELS[src], fontsize=11)
        axes[c, 0].set_ylabel(ch)
        images.append(row)
    sup = fig.suptitle(f"{title}, frame {frames[-1]}", fontsize=11)  # the full text, so tight_layout leaves room for it
    fig.tight_layout()
    fig.canvas.draw()
    size = fig.canvas.get_width_height()
    writer = imageio_ffmpeg.write_frames(str(path), size, fps=fps, macro_block_size=1)
    writer.send(None)
    for t, frame in enumerate(frames):
        for c in range(len(channels)):
            for col, src in enumerate(SOURCES):
                images[c][col].set_data(data[src][c, t].T)
        sup.set_text(f"{title}, frame {frame}")
        fig.canvas.draw()
        writer.send(np.asarray(fig.canvas.buffer_rgba())[..., :3].copy())
    writer.close()
    plt.close(fig)


if __name__ == "__main__":
    result = write_panels(Path(sys.argv[1]))
    for ch, by_src in result.items():
        print(ch, {s: {b: round(v, 3) for b, v in r.items()} for s, r in by_src.items()})
