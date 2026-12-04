"""The datasets the MAGI-1 pipeline can train and evaluate on, chosen once per process by the environment variable
MAGI_DATASET (default "euler", which is exactly the pipeline as it was before this module existed).

A dataset fixes: the channels and their order, the HDF5 files, the train/val split table, the normalization
statistics and which channels are logged by default, the conditioning scalars (one token set per scalar in the
DiT's T5 slot, windinet.scalar_embeddings) and the symmetries that map a simulation to another valid one.

    MAGI_DATASET=srba python -m magi_finetuning...

euler: The Well's euler_multi_quadrants, 256x256. Channels density, momentum_x, momentum_y, pressure, stored
       (..., x, y); conditioned on gamma; symmetric under the 8 flips / x-y swaps of the square.
srba:  2D_SRBA_OOOO, shock-induced R22 bubble collapse in air with open boundaries (ALPACA, 2D compressible Euler,
       two phases), 256x256, 93 frames of 0.7 us (the trimmed release; MAGI_DATASET=srba101: the old 101 frames). Channels density (logged), velocityX, velocityY, pressure, in the
       roles of the Euler channels so a VAE trained on Euler starts from matching channels. Conditioned on the shock
       Mach number (1.3, 1.7, 2.1) and the bubble count (1..5). Stored (..., y, x), the other way round from Euler
       (velocityX runs along the LAST stored axis: mass-equation fit on 3 train sims, R^2 0.57-0.77 against 0.00
       for the other pairing); the reader TRANSPOSES to Euler's (..., x, y), so in the model channel 1 is the
       velocity along axis -2 as in every Euler model (the 8-orientation training swaps channels with axes, so
       the Euler DiT's physics assumes this). Frame 0 holds only the bubbles at rest (uniform pressure, zero
       velocity); the planar shock enters through the low end of x (axis -2 after the transpose) around frame 10
       and runs along it. So the only symmetry is the mirror in y (axis -1 after the transpose, velocityY
       negated); bubble centres are placed symmetrically about the mid line (metadata: y in [0.03355, 0.06245]
       in the box [0.0288, 0.0672]).
       (The SRBA VAE run of 2026-11-19 morning, magi1_vae_srba_from_F3, still saw the stored (y, x) layout.)
"""

import os
import re
from dataclasses import dataclass, replace
from pathlib import Path

import h5py
import torch
from torch.utils.data import Dataset

REPO = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    channels: tuple[str, ...]  # model channel order (names as stored in the HDF5 groups)
    train_h5: str
    test_h5: str
    split_file: Path  # csv: sim_id, <scalars...>, split (train / val)
    stats_file: Path  # yaml: data_normalization_stats: {name or log_name: {mean, std, ...}}
    default_log_fields: tuple[str, ...]
    scalars: tuple[str, ...]  # conditioning scalars, in the order of the embedding's tokens
    scalar_ranges: dict  # name -> (min, max): mapped to [0, 1] by the embedding
    stored_yx: bool = False  # the h5 arrays are (..., y, x): the reader transposes them to Euler's (..., x, y)
    num_frames: int = 101  # snapshots per trajectory

    def conditioning(self, sim_id: str) -> list[float]:
        """The conditioning scalars of a simulation, from its id."""
        if self.name == "euler":
            return [float(sim_id.split("gamma")[1])]
        if self.name == "srba":
            return [srba_mach(sim_id), float(srba_bubbles(sim_id))]
        raise ValueError(self.name)

    def group(self, sim_id: str) -> tuple:
        """The stratum of a simulation (equal shares of each in subsets): gamma, or (Mach, bubble count)."""
        return tuple(round(v, 4) for v in self.conditioning(sim_id))

    def reader(self, h5_path, num_sim_frames: int | None = None) -> Dataset:
        if self.name == "euler":
            from windinet.training.shockwave_data import ShockWaveDataset

            return ShockWaveDataset(h5_path, num_sim_frames=num_sim_frames)
        return FieldsDataset(h5_path, self.channels, self.conditioning, num_sim_frames, transpose=self.stored_yx)


def srba_mach(sim_id: str) -> float:
    return float(re.search(r"_Mas([0-9.]+)_", sim_id).group(1))


def srba_bubbles(sim_id: str) -> int:
    return int(re.search(r"_sb(\d+)_", sim_id).group(1))


# From 2026-12-02 "srba" is the trimmed 93-frame release (HF FluidVerse/2D_SRBA_OOOO/256x256_trimmed_93_frames,
# Harish): the old 101 frames without the leading copies of the at-rest frame, new frame k = old frame k + 7 / 5 / 4
# at Mach 1.3 / 1.7 / 2.1 (exact), so frame 0 is the last at-rest frame and the shock is in frame 1. "srba101" is the
# old copy (every run before 2026-12-02: their skip-starts / frame-0 targets assume it).
SRBA_DIR = "/e/project1/e-dev-2026d09-262/ig_work/datasets/2D_SRBA_OOOO/256x256_trimmed_93_frames"
SRBA101_DIR = "/e/project1/e-dev-2026d09-262/neptuna_datasets/2D_SRBA_OOOO/256x256"

DATASETS = {
    "euler": DatasetSpec(
        name="euler",
        channels=("density", "momentum_x", "momentum_y", "pressure"),
        train_h5="/e/project1/e-dev-2026d09-262/datasets/euler_mq_dataset/256x256_ds/train.h5",
        test_h5="/e/project1/e-dev-2026d09-262/datasets/euler_mq_dataset/256x256_ds/test.h5",
        split_file=REPO / "configs" / "magi1" / "train_val_split_256.csv",
        stats_file=REPO / "configs" / "finetune_vae" / "euler_mq_256_only_train.yaml",
        default_log_fields=(),
        scalars=("gamma",),
        scalar_ranges={"gamma": (1.0, 2.0)},
    ),
    "srba": DatasetSpec(
        name="srba",
        channels=("density", "velocityX", "velocityY", "pressure"),
        train_h5=f"{SRBA_DIR}/train.h5",
        test_h5=f"{SRBA_DIR}/test.h5",
        split_file=REPO / "configs" / "magi1" / "srba_train_val_split_256.csv",
        stats_file=REPO / "configs" / "magi1" / "srba_256_stats.yaml",
        default_log_fields=("density",),  # not pressure: no statistics of log(pressure) yet
        scalars=("mach", "bubbles"),
        scalar_ranges={"mach": (1.3, 2.1), "bubbles": (1.0, 5.0)},
        stored_yx=True,
        num_frames=93,
    ),
}
DATASETS["srba101"] = replace(DATASETS["srba"], train_h5=f"{SRBA101_DIR}/train.h5", test_h5=f"{SRBA101_DIR}/test.h5",
                              num_frames=101)  # name stays "srba": same conditioning, stats, symmetries


def active() -> DatasetSpec:
    name = os.environ.get("MAGI_DATASET", "euler")
    if name not in DATASETS:
        raise ValueError(f"MAGI_DATASET={name!r}: not one of {sorted(DATASETS)}")
    return DATASETS[name]


class FieldsDataset(Dataset):
    """One simulation per HDF5 group with one dataset per field, (T, 1, H, W) float64 (the FluidVerse layout).
    Returns {channel: (T, H, W) float32, "meta": {"scalars": [...]}, "id": sim id}, like ShockWaveDataset;
    transpose: the last two axes swapped (stored (y, x) -> (x, y))."""

    def __init__(self, h5_path, channels, conditioning, num_sim_frames: int | None = None, transpose: bool = False):
        self.h5_path, self.channels, self.conditioning = str(h5_path), tuple(channels), conditioning
        self.num_sim_frames, self.transpose = num_sim_frames, transpose
        self.file = None
        with h5py.File(self.h5_path, "r") as f:
            self.ids = sorted(f.keys())

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, index):
        if self.file is None:  # opened per worker process
            self.file = h5py.File(self.h5_path, "r")
        sim_id = self.ids[index]
        group = self.file[sim_id]
        frames = slice(None, self.num_sim_frames)
        sample = {name: torch.from_numpy(group[name][frames, 0]).float() for name in self.channels}
        if self.transpose:
            sample = {name: field.transpose(-2, -1).contiguous() for name, field in sample.items()}
        sample["meta"] = {"scalars": self.conditioning(sim_id)}
        sample["id"] = sim_id
        return sample


# SRBA's 8 symmetries with the velocity in the shock's frame (train_onestep --d4-shock, train_vae --d4-shock)
SHOCK_SYMMETRIES = [(swap, flip_x, flip_y) for swap in (False, True) for flip_x in (False, True) for flip_y in (False, True)]


def shock_transform(fields, symmetry, perp_channel: int, inverse: bool = False):
    """SRBA under one of the 8 symmetries of the square, with the velocity kept in the shock's own frame: the
    channels are never swapped (velocityX stays the velocity along the shock's travel, velocityY across it), so
    each channel keeps the statistics its normalization and the VAE were fit on. Fields (B, C, T, X, Y), physical
    or normalized: x and y swapped first, then the flips (inverse: flips first, as eval.sampling_sweep.transform);
    a reflection (odd number of swap / flips) negates the perpendicular velocity. (False, False, True) is
    --mirror-y."""
    swap, flip_x, flip_y = symmetry

    def flips(f):
        dims = [axis for axis, on in ((-2, flip_x), (-1, flip_y)) if on]
        return f.flip(dims) if dims else f

    swapped = lambda f: f.transpose(-2, -1) if swap else f
    out = (swapped(flips(fields)) if inverse else flips(swapped(fields))).clone()
    if (swap + flip_x + flip_y) % 2:
        out[:, perp_channel] = -out[:, perp_channel]
    return out


def shock_direction(symmetry) -> list[float]:
    """The shock's travel direction (dx, dy) after the symmetry (in the data it travels along +x)."""
    swap, flip_x, flip_y = symmetry
    d = [0.0, 1.0] if swap else [1.0, 0.0]
    return [-d[0] if flip_x else d[0], -d[1] if flip_y else d[1]]
