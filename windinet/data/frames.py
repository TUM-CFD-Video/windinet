"""Frame-level access to the datasets in `specs`: train/val/test splits, frame or trajectory samplers, symmetries."""

from __future__ import annotations

import json
import os
import random
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from windinet.data.specs import EULERMQ, Spec

T = TypeVar("T")
SYMMETRIES = 8  # D4: symmetries of the equations and the open boundaries of both datasets, `symmetry`
ALIGN = 8  # the Wan VAE's spatial downsampling: crops on this grid keep the full frame's latent grid


def sim_ids(h5_path: str | Path) -> list[str]:
    """Sorted simulation ids of an HDF5 file."""
    with h5py.File(h5_path, "r") as f:
        return sorted(f.keys())


def split_ids(ids: list[str], test_every: int = 5, test_gamma: float | None = None) -> tuple[list[str], list[str]]:
    """Every `test_every`-th simulation of each gamma goes to test; with `test_gamma`, that gamma is the test set."""
    by_gamma: dict[float, list[str]] = defaultdict(list)
    for sid in sorted(ids):
        by_gamma[round(EULERMQ.scalars(sid)["gamma"], 3)].append(sid)
    if test_gamma is not None:
        test = by_gamma.pop(round(test_gamma, 3))
        return [sid for sims in by_gamma.values() for sid in sims], test
    train, test = [], []
    for sims in by_gamma.values():
        for i, sid in enumerate(sims):
            (test if i % test_every == 0 else train).append(sid)
    return train, test


def val_split(ids: list[str], n_val: int = 500, seed: int = 42) -> tuple[list[str], list[str]]:
    """The LTX baseline's split: sorted ids shuffled with a seeded torch generator, the last `n_val` held out."""
    ids = sorted(ids)
    perm = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).tolist()
    return [ids[i] for i in perm[:-n_val]], [ids[i] for i in perm[-n_val:]]


def val_cells(
    ids: list[str], per_cell: int, seed: int, scalars: Callable[[str], dict[str, float]]
) -> tuple[list[str], list[str]]:
    """`per_cell` random validation sims from each cell of equal scalars, the rest train; both sorted."""
    cells: dict[tuple, list[str]] = defaultdict(list)
    for sid in sorted(ids):
        cells[tuple(scalars(sid).values())].append(sid)
    rng = random.Random(seed)
    val = {sid for key in sorted(cells) for sid in rng.sample(cells[key], per_cell)}
    return sorted(set(ids) - val), sorted(val)


def splits(
    spec: Spec,
    h5_path: str,
    test_h5: str | None = None,
    val_sims: int = 500,
    split_seed: int = 42,
    test_every: int = 5,
    test_gamma: float | None = None,
) -> dict[str, tuple[str, list[str]]]:
    """{'train' | 'val' | 'test': (h5 file, sim ids)}. With `test_h5` the LTX protocol: validation sims held out of
    the training file (per cell if the spec says so), the test file whole; else (eulermq only) one file split by
    `split_ids`, and val = test."""
    ids = sim_ids(h5_path)
    if test_h5:
        if spec.val_per_cell:
            train, val = val_cells(ids, spec.val_per_cell, split_seed, spec.scalars)
        else:
            train, val = val_split(ids, val_sims, split_seed)
        return {"train": (h5_path, train), "val": (h5_path, val), "test": (test_h5, sim_ids(test_h5))}
    if spec is not EULERMQ:
        raise ValueError(f"{spec.name} needs data.test_h5")
    train, held_out = split_ids(ids, test_every, test_gamma)
    return {"train": (h5_path, train), "val": (h5_path, held_out), "test": (h5_path, held_out)}


def retry(attempt: Callable[[], T], errors: type[Exception], before_retry: Callable[[], None] = lambda: None) -> T:
    """attempt(), up to 8 times on `errors`: many ranks on a network file system fail transiently. Backoff with
    jitter, so ranks that collided do not retry in lockstep."""
    for n in range(8):
        try:
            return attempt()
        except errors:
            if n == 7:
                raise
            base = 0.5 * 2**n
            time.sleep(base + random.uniform(0, base))
            before_retry()
    raise AssertionError("unreachable")


def open_h5(path: Path) -> h5py.File:
    """Read-only, retried. The sims of a train.h5 are external links into files next to it; HDF5_EXT_PREFIX resolves
    them there, not from the cwd."""
    os.environ["HDF5_EXT_PREFIX"] = str(path.parent)
    return retry(lambda: h5py.File(path, "r", locking=False), OSError)


def read_field(group: h5py.Group, name: str, frames) -> np.ndarray:
    """A stored field; log_<f> as ln of the stored f, in float64 before the cast."""
    x = group[name.removeprefix("log_")][frames, 0]
    return np.log(x) if name.startswith("log_") else x


class FrameSampler(Dataset):
    """One item = `frames_per_item` frames of one simulation, fields [k, C, H, W] in `spec.fields` order and physical
    units, plus its scalars [S].

    Only the chosen frames are read from HDF5. `seed` None: random frames per access (training), else fixed
    (evaluation). `consecutive`: a clip (every `stride`-th frame) instead of frames spread over the trajectory.
    `frames_per_item` None: the whole trajectory in order (every `stride`-th frame, 4k + 1 of them). `augment`: every
    item under a random one of these elements of `symmetry` (`orientations`); empty = none. `dense`: every frame from
    the first chosen one to the last."""

    def __init__(
        self,
        h5_path: str | Path,
        ids: list[str],
        frames_per_item: int | None,
        seed: int | None = None,
        consecutive: bool = False,
        stride: int = 1,
        augment: Sequence[int] = (),
        *,
        spec: Spec,
        dense: bool = False,
    ):
        self.file = None  # opened on first use, so every DataLoader worker has its own handle
        self.h5_path = Path(h5_path)
        if not self.h5_path.is_file():
            raise FileNotFoundError(self.h5_path)
        self.ids = list(ids)
        self.k = frames_per_item
        self.seed = seed
        self.consecutive = consecutive
        self.stride = stride
        self.augment = augment
        self.spec = spec
        self.dense = dense

    def __len__(self) -> int:
        return len(self.ids)

    def __del__(self):
        if self.file is not None:
            self.file.close()

    def group(self, sid: str) -> h5py.Group:
        """The HDF5 group of sim `sid`; a failed lookup reopens the file and retries."""
        if self.file is None:
            self._open()
        return retry(lambda: self.file[sid], KeyError, self._reopen)

    def _open(self) -> None:
        """First open, staggered by rank; then one sim per external file, so those files open now and not scattered
        through training."""
        time.sleep(0.3 * int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0"))))
        self.file = open_h5(self.h5_path)
        targets = {}
        for sid in self.ids:
            targets.setdefault(getattr(self.file.get(sid, getlink=True), "filename", None), sid)
        for sid in targets.values():
            self.group(sid)

    def _reopen(self) -> None:
        self.file.close()
        self.file = open_h5(self.h5_path)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        sid = self.ids[idx]
        group = self.group(sid)
        n_frames = group[self.spec.fields[0].removeprefix("log_")].shape[0]
        if self.k is None:  # the whole trajectory, every stride-th frame, 4k + 1 of them (what Wan's VAE takes)
            strided = range(0, n_frames, self.stride)
            frames = list(strided)[: (len(strided) - 1) // 4 * 4 + 1]
        else:
            k = self.k
            # fixed frames belong to the sim, not to its list position, so a sharded loader evaluates the same clips
            rng = random if self.seed is None else random.Random(f"{self.seed}/{sid}")
            if self.consecutive:
                start = rng.randrange(n_frames - (k - 1) * self.stride)
                frames = list(range(start, start + k * self.stride, self.stride))
            else:
                frames = sorted(rng.sample(range(n_frames), k))
        if self.dense:
            frames = list(range(frames[0], frames[-1] + 1))
        fields = self.read(idx, frames)
        if self.augment:
            fields = symmetry(fields, random.choice(self.augment), self.spec)
        return fields, torch.tensor(list(self.spec.scalars(sid).values()), dtype=torch.float32)

    def read(self, idx: int, frames: list[int]) -> torch.Tensor:
        """Fields [len(frames), C, H, W] of sim idx at these (increasing) frames, physical units."""
        group = self.group(self.ids[idx])
        return torch.from_numpy(np.stack([read_field(group, n, frames) for n in self.spec.fields], axis=1)).float()

    def variance(self, idx: int) -> torch.Tensor:
        """Population variance per field of sim idx over all its stored frames, float64. [C]"""
        group = self.group(self.ids[idx])
        return torch.tensor([read_field(group, n, slice(None)).astype(np.float64).var() for n in self.spec.fields])


def symmetry(fields: torch.Tensor, k: int, spec: Spec) -> torch.Tensor:
    """Element k (0..7) of D4 on fields [..., C, H, W] in `spec.fields` order, as `turn` on the grid; the vector's
    components swap and change sign with the axes."""
    fields = turn(fields, k)
    if spec.vector is None:
        return fields
    h, w = (spec.fields.index(n) for n in spec.vector)
    if k & 1:
        order = list(range(fields.shape[-3]))
        order[h], order[w] = w, h
        fields = fields[..., order, :, :]
    for bit, c in ((2, h), (4, w)):
        if k & bit:  # turn flipped a copy, so the sign change leaves the input alone
            fields[..., c, :, :] = -fields[..., c, :, :]
    return fields


def orientations(spec: Spec, which: str = "all") -> list[int]:
    """The elements of `symmetry` to augment with: all, or (flow) those that keep `spec.direction`."""
    return [k for k in range(SYMMETRIES) if which == "all" or turn_vector(spec.direction, k) == spec.direction]


def turn_vector(v: tuple[float, float], k: int) -> tuple[float, float]:
    """Element k of D4 on a vector's (H, W) components, as `symmetry` turns the dataset's vector field."""
    h, w = v[::-1] if k & 1 else v
    return (-h if k & 2 else h, -w if k & 4 else w)


def turn(x: torch.Tensor, k: int) -> torch.Tensor:
    """Element k of D4 on the grid alone [..., H, W]: bit 0 swaps the axes, bits 1 and 2 flip H and W."""
    if k & 1:
        x = x.transpose(-2, -1)
    for bit, dim in ((2, -2), (4, -1)):
        if k & bit:
            x = x.flip(dim)
    return x


def crop(fields: torch.Tensor, crops: dict[int, float], key: str) -> torch.Tensor:
    """A square window per item of [B, ..., H, W], shared by its frames and fields: size by key, corner on ALIGN."""
    size = random.Random(key).choices(list(crops), list(crops.values()))[0]
    windows = []
    for item in fields:
        top, left = (ALIGN * random.randrange((n - size) // ALIGN + 1) for n in fields.shape[-2:])
        windows.append(item[..., top : top + size, left : left + size])
    return torch.stack(windows)


def endless(loader):
    """Loop over a loader forever; unlike itertools.cycle it keeps no copy of what it yielded."""
    while True:
        yield from loader


def load_field_stats(stats_json: str | Path) -> dict[str, dict]:
    """scripts/wan/field_stats.py output: {field or log_field: {mean, std, min, max, ...}}."""
    return json.loads(Path(stats_json).read_text())["data_normalization_stats"]
