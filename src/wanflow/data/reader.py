"""HDF5 access to the datasets in `specs`: simulation ids, retried opens, stored fields, field statistics."""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import h5py
import numpy as np

T = TypeVar("T")


def sim_ids(h5_path: str | Path) -> list[str]:
    """Sorted simulation ids of an HDF5 file."""
    with h5py.File(h5_path, "r") as f:
        return sorted(f.keys())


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


def load_field_stats(stats_json: str | Path) -> dict[str, dict]:
    """scripts/data/field_stats.py output: {field or log_field: {mean, std, min, max, ...}}."""
    return json.loads(Path(stats_json).read_text())["data_normalization_stats"]
