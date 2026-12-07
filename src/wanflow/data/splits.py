"""Train, validation and test simulations of the datasets in `specs`."""

from __future__ import annotations

import random
from collections import defaultdict
from collections.abc import Callable

import torch

from wanflow.data.reader import sim_ids
from wanflow.data.specs import EULERMQ, Spec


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
