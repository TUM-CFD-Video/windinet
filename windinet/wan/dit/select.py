"""Weight selection (Xu et al., Initializing Models with Larger Ones, ICLR 2024): a smaller Wan transformer starts
with every weight a sub-tensor of the pretrained one, the same indices wherever a dimension recurs."""

from __future__ import annotations

import re

import torch
from diffusers import WanTransformer3DModel


def spaced(n: int, k: int) -> torch.Tensor:
    """`k` evenly spaced indices into range(n), first and last included."""
    return torch.linspace(0, n - 1, k).round().long()


def rotary_parts(head_dim: int) -> list[int]:
    """Wan's split of a head into its t, h, w rotary parts (diffusers WanRotaryPosEmbed)."""
    hw = 2 * (head_dim // 6)
    return [head_dim - 2 * hw, hw, hw]


def head_dims(big: int, small: int) -> torch.Tensor:
    """`small` of a `big` head's dims, whole rotary pairs: pair j of n in a part turns at theta^(-j/n), so small pair j
    takes the big pair whose frequency is closest."""
    picks, start = [], 0
    for b, s in zip(rotary_parts(big), rotary_parts(small), strict=True):
        pairs = start + 2 * (torch.arange(s // 2) * b / s).round().long()
        picks.append(torch.stack([pairs, pairs + 1], 1).flatten())
        start += b
    return torch.cat(picks)


@torch.no_grad()
def select_weights(small: WanTransformer3DModel, big: WanTransformer3DModel, blocks: str) -> None:
    """Copy into every parameter of `small` its slice of `big`: the first or evenly spaced blocks, the width through
    evenly spaced whole heads and rotary-matched head dims, the FFN hidden evenly spaced."""
    b, s = big.config, small.config
    heads = spaced(b.num_attention_heads, s.num_attention_heads)
    width = (heads[:, None] * b.attention_head_dim + head_dims(b.attention_head_dim, s.attention_head_dim)).flatten()
    inner = b.num_attention_heads * b.attention_head_dim
    index = {
        inner: width,
        6 * inner: (torch.arange(6)[:, None] * inner + width).flatten(),  # the time projection: 6 modulation vectors
        b.ffn_dim: spaced(b.ffn_dim, s.ffn_dim),
    }
    chosen = (torch.arange(s.num_layers) if blocks == "first" else spaced(b.num_layers, s.num_layers)).tolist()
    pretrained = dict(big.named_parameters())
    for name, param in small.named_parameters():
        weight = pretrained[re.sub(r"^blocks\.(\d+)", lambda m: f"blocks.{chosen[int(m[1])]}", name)]
        for axis, (n, k) in enumerate(zip(weight.shape, param.shape, strict=True)):
            if n != k:
                weight = weight.index_select(axis, index[n])
        param.copy_(weight)
