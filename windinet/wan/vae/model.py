"""Wan 2.1 VAE with normalised latents, frozen unless `train` says otherwise.

    rgb [B, 3, F, H, W] in (-1, 1), F = 4k + 1   --encode-->   z [B, 16, (F-1)/4 + 1, H/8, W/8]   (16: latent_channels)

`encode` standardises with the checkpoint's own latents_mean / latents_std (what the Wan pipeline feeds its
transformer, so natural-video latents look like N(0, 1) per channel); `decode` undoes that.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import partial

import torch
from diffusers import AutoencoderKLWan
from diffusers.models.autoencoders.autoencoder_kl_wan import WanAttentionBlock, WanCausalConv3d, WanResidualBlock
from torch import nn
from torch.nn.functional import pad
from torch.utils.checkpoint import checkpoint

from windinet.wan import REPO
from windinet.wan.dit.model import autocast

TEMPORAL = 4  # frames per latent frame


class WanVAE:
    """`train`: 'none' (frozen), 'io' (encoder.conv_in and decoder.conv_out, the field interface), 'decoder'
    (decoder + post_quant_conv, latents unchanged) or 'all'. `channels` > 3: the VAE reads and writes that many
    channels (`widen_io`, the new ones started by `channel_init`); `latent_channels` > 16: that many latent channels
    (`widen_latents`); the widened layers in the io group. `decoder_attention`, `decoder_resblocks`: decoder up
    blocks that get a zero-initialised attention or residual block on their input, in the io group.
    `stack` > 1: each frame read and written with the `stack` - 1 frames before it as channel slots (`stack_io`).
    `checkpointing`: recompute the blocks in backward (memory for time). `precision` 'mixed': bf16 autocast inside
    encode and decode when gradients flow, fp32 weights and outputs."""

    def __init__(
        self,
        device: torch.device | str = "cuda",
        dtype: torch.dtype = torch.float32,
        repo: str = REPO,
        train: str = "none",
        channels: int = 3,
        latent_channels: int = 16,
        channel_init: str = "zero",
        checkpointing: bool = False,
        precision: str = "fp32",
        decoder_attention: Sequence[int] = (),
        decoder_resblocks: Sequence[int] = (),
        stack: int = 1,
    ):
        # fp32 on purpose: the Wan pipeline keeps its VAE in fp32
        vae = AutoencoderKLWan.from_pretrained(repo, subfolder="vae", torch_dtype=dtype)
        self.copies = latent_channels // vae.config.z_dim  # of Wan's 16 channels; the config keeps its 16 statistics
        if channels > 3:
            widen_io(vae, channels, channel_init == "copy")
        if stack > 1:
            stack_io(vae, stack)
        self.stack = stack
        widened = ()
        if self.copies > 1:
            widen_latents(vae, latent_channels)
            widened = (vae.encoder.conv_out, vae.quant_conv, vae.post_quant_conv, vae.decoder.conv_in)
        widened += add_decoder_blocks(vae, decoder_attention, decoder_resblocks)
        self.vae = vae.to(device).eval().requires_grad_(False)
        io = (vae.encoder.conv_in, vae.decoder.conv_out)  # the field interface: its own lr in the VAE stage
        trainable = {"none": [], "io": io, "decoder": [vae.decoder, vae.post_quant_conv], "all": [vae]}[train]
        for module in trainable:
            module.requires_grad_(True)
        self.trainable_params = [p for p in vae.parameters() if p.requires_grad]
        # widened latent layers and new decoder blocks too: they start at zero or as copies and need the higher lr
        self.io_params = [p for m in (*io, *widened) for p in m.parameters() if p.requires_grad]
        if precision == "mixed":  # bf16 rounding of the output, amplified by the adapter's atanh, wrecks conv_out
            for conv in io:
                conv.forward = _fp32(conv.forward)
        if checkpointing:  # recompute each block in backward: a clip's graph is several times the memory
            for block in [*vae.encoder.down_blocks, *vae.decoder.up_blocks]:
                block.forward = _checkpointed(block.forward)
        self.dtype = dtype
        self.precision, self.device = precision, torch.device(device)
        shape = (1, -1, 1, 1, 1)
        self.latents_mean, self.latents_std = (
            torch.tensor(v, device=device, dtype=dtype).repeat(self.copies).view(shape)
            for v in (vae.config.latents_mean, vae.config.latents_std)
        )

    def _autocast(self) -> torch.autocast:
        """bf16 only where gradients flow: evaluation stays fp32, comparable across runs."""
        return autocast(self.precision if torch.is_grad_enabled() else "fp32", self.device)

    @staticmethod
    def pad_frames(x: torch.Tensor) -> torch.Tensor:
        """Repeat the last frame until F = 4k + 1, the frame counts the causal encoder reads (1 + 4 + 4 ...)."""
        f = x.shape[2]
        target = math.ceil((f - 1) / TEMPORAL) * TEMPORAL + 1
        return x if target == f else torch.cat([x, x[:, :, -1:].expand(-1, -1, target - f, -1, -1)], dim=2)

    def encode(self, rgb: torch.Tensor) -> torch.Tensor:
        """Deterministic (posterior mean), normalised latents. Differentiable w.r.t. `rgb`."""
        return self.posterior(rgb)[0]

    def posterior(self, rgb: torch.Tensor, sample: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """Normalised latents (posterior mean, or a draw with `sample`) and KL(q(z|x) || N(0, I)) of the raw
        posterior, mean per latent element."""
        with self._autocast():
            dist = self.vae.encode(self.pad_frames(self.stacked(rgb)).to(self.dtype)).latent_dist
        z = dist.sample() if sample else dist.mode()
        mean, logvar = dist.mean.float(), dist.logvar.float()
        kl = 0.5 * (mean.square() + logvar.exp() - 1 - logvar).mean()
        return (z.to(self.dtype) - self.latents_mean) / self.latents_std, kl

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        with self._autocast():
            rgb = self.vae.decode(z * self.latents_std + self.latents_mean).sample
        return self.unstacked(rgb.to(self.dtype))  # fp32 for the adapter's atanh near +-1

    def stacked(self, x: torch.Tensor) -> torch.Tensor:
        """[B, C, 1 + stack k, H, W] -> [B, stack C, 1 + k, H, W]: frame 0 and every stack-th after it with the frames
        before it as channel slots, the kept frame last; frame 0 fills its own slots."""
        x = torch.cat([x[:, :, :1].expand(-1, -1, self.stack - 1, -1, -1), x], 2)
        return x.unflatten(2, (-1, self.stack)).permute(0, 3, 1, 2, 4, 5).flatten(1, 2)

    def unstacked(self, x: torch.Tensor) -> torch.Tensor:
        """Inverse of `stacked`, the copies of frame 0 dropped."""
        x = x.unflatten(1, (self.stack, -1)).permute(0, 2, 3, 1, 4, 5).flatten(2, 3)
        return x[:, :, self.stack - 1 :]


def widen_io(vae: AutoencoderKLWan, channels: int, copy: bool = False) -> None:
    """Extra input slots of encoder.conv_in and output slots of decoder.conv_out. Zero: on the first three channels
    the widened VAE is the pretrained one, the new channels start ignored and decoded as zero. `copy`: each new slot
    is the mean of the pretrained ones, the inputs scaled by 3 / channels so equal channels meet the pretrained conv."""
    for conv, dim in ((vae.encoder.conv_in, 1), (vae.decoder.conv_out, 0)):
        scale = conv.weight.shape[1] / channels if copy and dim else 1
        conv.weight = nn.Parameter(_widen(conv.weight.data, dim, channels, copy) * scale)
        if dim == 0:
            conv.bias = nn.Parameter(_widen(conv.bias.data, 0, channels, copy))
        conv.in_channels, conv.out_channels = conv.weight.shape[1], conv.weight.shape[0]


def stack_io(vae: AutoencoderKLWan, stack: int) -> None:
    """encoder.conv_in and decoder.conv_out take `stack` slots of channels, the last one the kept frame's: zero input
    weights on the earlier slots, output rows copied from the kept frame's, so the kept frames go through as before and
    each earlier frame starts as its kept frame. A state of the unstacked convolutions loads stacked the same way."""
    for conv, dim in ((vae.encoder.conv_in, 1), (vae.decoder.conv_out, 0)):
        for name, p in conv.named_parameters(recurse=False):
            if p.dim() > dim:
                setattr(conv, name, nn.Parameter(_stacked(p.data, dim, stack)))
        conv.in_channels, conv.out_channels = conv.weight.shape[1], conv.weight.shape[0]
        conv._register_load_state_dict_pre_hook(partial(_load_stacked, conv, dim, stack))


def _stacked(t: torch.Tensor, dim: int, stack: int) -> torch.Tensor:
    return torch.cat([t if dim == 0 else torch.zeros_like(t)] * (stack - 1) + [t], dim)


def _load_stacked(conv: nn.Module, dim: int, stack: int, state: dict, prefix: str, *_) -> None:
    for name, p in conv.named_parameters(recurse=False):
        t = state.get(prefix + name)
        if t is not None and t.dim() > dim and t.shape[dim] * stack == p.shape[dim]:
            state[prefix + name] = _stacked(t, dim, stack)


def _widen(t: torch.Tensor, dim: int, size: int, copy: bool) -> torch.Tensor:
    """`t` grown to `size` along `dim` with zeros or with copies of its mean along `dim`."""
    shape = list(t.shape)
    shape[dim] = size - t.shape[dim]
    new = t.mean(dim, keepdim=True).expand(shape) if copy else t.new_zeros(shape)
    return torch.cat([t, new], dim)


def widen_latents(vae: AutoencoderKLWan, channels: int) -> None:
    """`channels` latent channels, a multiple of z_dim: every new channel copies an old one in the encoder (mean and
    logvar rows of encoder.conv_out, quant_conv and post_quant_conv block-diagonal per copy) and starts ignored by the
    decoder (zero columns of decoder.conv_in), so the round trip is the pretrained one."""
    n = vae.config.z_dim
    copies = channels // n
    means = torch.arange(n).repeat(copies)
    posterior = torch.cat([means, means + n])  # chunk(2): means, then logvars
    _copy_rows(vae.encoder.conv_out, posterior)
    for conv, index in ((vae.quant_conv, posterior), (vae.post_quant_conv, means)):
        _copy_rows(conv, index)
        own = torch.arange(len(index)) // n % copies  # which copy each channel belongs to
        block = (own[:, None] == own[None, :]).to(conv.weight)[..., None, None, None]
        conv.weight = nn.Parameter(conv.weight.data[:, index] * block)
    conv = vae.decoder.conv_in
    conv.weight = nn.Parameter(pad(conv.weight, [0, 0] * 3 + [0, channels - n]))
    for c in (vae.encoder.conv_out, vae.quant_conv, vae.post_quant_conv, conv):
        c.in_channels, c.out_channels = c.weight.shape[1], c.weight.shape[0]


def add_decoder_blocks(vae: AutoencoderKLWan, attention: Sequence[int], resblocks: Sequence[int]) -> tuple:
    """An attention or residual block on the input of these decoder up blocks, its last layer zeroed so the decoder
    starts as it was; saved as decoder.up_blocks.<i>.attention or .resblock. Returns the new blocks."""
    ups = vae.decoder.up_blocks
    dims = [b.in_dim for b in ups]
    new = [_prepend(ups[i], "resblock", _zeroed(WanResidualBlock(dims[i], dims[i]), "conv2")) for i in resblocks]
    new += [_prepend(ups[i], "attention", _zeroed(WanAttentionBlock(dims[i]), "proj")) for i in attention]
    # decode sizes its causal-conv cache by this count, taken when the VAE was built
    vae._cached_conv_counts["decoder"] = sum(isinstance(m, WanCausalConv3d) for m in vae.decoder.modules())
    return tuple(new)


def _zeroed(module: nn.Module, last: str) -> nn.Module:
    layer = getattr(module, last)
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return module


def _prepend(block: nn.Module, name: str, module: nn.Module) -> nn.Module:
    """`module` runs on the input of `block`; a residual block takes its slots of the frame cache first."""
    block.add_module(name, module)
    forward = block.forward
    cached = isinstance(module, WanResidualBlock)

    def run(x, feat_cache=None, feat_idx=[0], **kw):  # noqa: B006 (the diffusers block signature)
        # attention returns permuted strides; contiguous keeps the decode bit-exact
        x = module(x, feat_cache, feat_idx) if cached else module(x).contiguous()
        return forward(x, feat_cache, feat_idx, **kw)

    block.forward = run
    return module


def _copy_rows(conv: nn.Conv3d, index: torch.Tensor) -> None:
    """The output channels of `conv` become its channels `index`."""
    conv.weight, conv.bias = nn.Parameter(conv.weight.data[index]), nn.Parameter(conv.bias.data[index])


def _fp32(forward):
    """Run a module's forward in fp32 under an active autocast."""

    def run(*args, **kw):
        args = [a.float() if torch.is_tensor(a) else a for a in args]
        kw = {k: v.float() if torch.is_tensor(v) else v for k, v in kw.items()}
        with torch.autocast(args[0].device.type, enabled=False):
            return forward(*args, **kw)

    return run


def _checkpointed(block_forward):
    """Checkpoint a Wan block that reads and advances a per-pass frame cache: the forward pass runs on the real
    cache, the recompute in backward on a scratch copy of the entries this block consumed, so the caches of
    the whole pass are not kept alive until backward."""

    def forward(x, feat_cache=None, feat_idx=[0], **kw):  # noqa: B006 (the diffusers block signature)
        if feat_cache is None or not torch.is_grad_enabled():
            return block_forward(x, feat_cache, feat_idx, **kw)
        ctx = {"cache": feat_cache, "start": feat_idx[0]}

        def run(x):
            if "consumed" not in ctx:  # forward pass
                return block_forward(x, ctx["cache"], feat_idx, **kw)
            scratch = [None] * ctx["start"] + ctx["consumed"]  # recompute: the same entries at the same indices
            return block_forward(x, scratch, [ctx["start"]], **kw)

        before = list(feat_cache)
        out = checkpoint(run, x, use_reentrant=False)
        ctx["consumed"], ctx["cache"] = before[ctx["start"] : feat_idx[0]], None  # drop the live cache reference
        return out

    return forward
