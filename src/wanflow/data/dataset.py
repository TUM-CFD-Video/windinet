"""Frame and trajectory datasets over the HDF5 files of `specs`."""

from __future__ import annotations

import os
import random
import time
from collections.abc import Sequence
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from wanflow.data.augment import symmetry
from wanflow.data.reader import open_h5, read_field, retry
from wanflow.data.specs import Spec


class FrameDataset(Dataset):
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


def endless(loader):
    """Loop over a loader forever; unlike itertools.cycle it keeps no copy of what it yielded."""
    while True:
        yield from loader
