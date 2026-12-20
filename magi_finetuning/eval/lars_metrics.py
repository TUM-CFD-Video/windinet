"""Lars's detail metrics, so our numbers sit next to his Wan tables: copied unchanged from the dev-lars/main branch,
src/wanflow/metrics.py (commit 749360ae). Inputs are one simulation's trajectory [N frames, C, H, W].

- lde: local detail-energy error per field (0 = the truth's detail; blur and spurious detail both raise it, small
  shifts barely count).
- shift: front displacement per field in pixels (on the steepest quarter of 32 px tiles, the best shift within 12 px).

Both are unchanged by an affine rescaling of a field, so our normalized fields (log density, velocities, pressure)
give the same values as his physical ones."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def gauss(x: torch.Tensor, sigma: float) -> torch.Tensor:
    """Separable Gaussian blur of [N, C, H, W], radius 3 sigma, edge padding."""
    r = int(3 * sigma + 0.5)
    k = torch.exp(-(torch.arange(-r, r + 1, device=x.device, dtype=x.dtype) ** 2) / (2 * sigma**2))
    k, (n, c, h, w) = k / k.sum(), x.shape
    y = F.conv2d(F.pad(x.reshape(n * c, 1, h, w), (r, r, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(y, (0, 0, r, r), mode="replicate"), k.view(1, 1, -1, 1)).reshape(n, c, h, w)


def lde(x_hat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Local detail-energy error per field: sum |A(x_hat) - A(x)| / sum A(x), A the local (8 px) amplitude of the
    detail below 2 px blur. Tolerates small shifts, penalises blur and spurious detail (0 = the truth's detail). [C]."""

    def amp(t: torch.Tensor) -> torch.Tensor:
        return gauss((t - gauss(t, 2.0)).square(), 8.0).clamp(min=0).sqrt()

    a_hat, a = amp(x_hat), amp(x)
    return (a_hat - a).abs().sum((0, 2, 3)) / (a.sum((0, 2, 3)) + 1e-8)


def shift(x_hat: torch.Tensor, x: torch.Tensor, radius: int = 12, tile: int = 32, top: float = 0.25) -> torch.Tensor:
    """Front displacement per field in pixels: on the `top` share of tiles with the steepest truth, the best integer
    shift of the prediction within `radius`; mean |shift| over the tiles it fits (removes half their error or more),
    0 if none. [C]."""
    tile = min(tile, *x.shape[-2:])

    def err(a: torch.Tensor) -> torch.Tensor:  # squared error per tile [N, C, tiles]
        return F.avg_pool2d((a - x).square(), tile).flatten(2)

    grad = F.pad(x.diff(dim=-1)[..., :-1, :].square() + x.diff(dim=-2)[..., :-1].square(), (0, 1, 0, 1))
    steep = F.avg_pool2d(grad, tile).flatten(2)
    front = steep >= steep.quantile(1 - top, dim=2, keepdim=True)
    pad, (h, w) = F.pad(x_hat, (radius,) * 4, mode="replicate"), x.shape[-2:]
    err0 = best = err(x_hat)
    dist = torch.zeros_like(best)
    offsets = [(dy, dx) for dy in range(-radius, radius + 1) for dx in range(-radius, radius + 1)]
    for dy, dx in sorted(offsets, key=lambda o: math.hypot(*o)):  # nearest first; a farther shift must gain 1 %, so
        e = err(pad[..., radius - dy : radius - dy + h, radius - dx : radius - dx + w])  # one along a front loses
        better = e < 0.99 * best
        dist, best = torch.where(better, math.hypot(dy, dx), dist), torch.where(better, e, best)
    fits = front & (best <= 0.5 * err0)
    return (dist * fits).sum((0, 2)) / fits.sum((0, 2)).clamp(min=1)
