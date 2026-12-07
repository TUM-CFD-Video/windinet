"""D4 symmetries of the datasets in `specs` and random crops on the VAE's grid."""

from __future__ import annotations

import random

import torch

from wanflow.data.specs import Spec

SYMMETRIES = 8  # D4: symmetries of the equations and the open boundaries of both datasets, `symmetry`
ALIGN = 8  # the Wan VAE's spatial downsampling: crops on this grid keep the full frame's latent grid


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
