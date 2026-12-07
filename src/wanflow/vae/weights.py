"""VAE weight files of a run folder: adapter, and vae or vae_<group> (.safetensors, older runs .pt); `load_weights` is
the inverse of `save_weights`."""

from __future__ import annotations

from pathlib import Path

import torch
import yaml

from wanflow.experiment.runs import load_state, save_state, weights_file
from wanflow.field_adapter import GroupedAdapter, group_tag


def vae_file(i: int, n_vaes: int) -> str:
    return f"vae_{group_tag(i)}.safetensors" if n_vaes > 1 else "vae.safetensors"


def save_weights(run_dir: Path, adapter: GroupedAdapter, vaes: list, weights_dir: str | None) -> None:
    """The adapter and, per fine-tuned VAE, its trainable tensors as vae or vae_<group>."""
    save_state(run_dir, "adapter.safetensors", adapter.state_dict())
    for i, vae in enumerate(vaes):
        if vae.trainable_params:
            state = {k: v.detach().cpu() for k, v in vae.vae.state_dict(keep_vars=True).items() if v.requires_grad}
            save_state(run_dir, vae_file(i, len(vaes)), state, weights_dir)


def load_weights(run: Path, adapter: GroupedAdapter | None, vaes: list, device: torch.device) -> None:
    """The adapter unless `adapter` is None; a VAE takes its own vae_<group>, else the run's shared vae, else stays
    pretrained."""
    if adapter is not None:
        adapter.load_state_dict(load_state(run / "adapter", device))
    for i, vae in enumerate(vaes):
        for path in (weights_file(run / vae_file(i, len(vaes))), weights_file(run / "vae")):
            if path.exists():
                if unknown := vae.vae.load_state_dict(load_state(path, device), strict=False).unexpected_keys:
                    raise RuntimeError(f"{path} has tensors the VAE lacks: {unknown[:4]}")  # e.g. decoder blocks
                break


def run_vaes(run: Path, device: torch.device, channels: int, **kw) -> list:
    """The VAEs of a VAE-stage run with its fine-tuned weights, frozen unless `kw` says otherwise: one per adapter group
    with train.vae_per_group, shaped by its config.yaml (`vae_shape`)."""
    from wanflow.vae.model import WanVAE  # diffusers only when a VAE is used

    cfg = yaml.safe_load((run / "config.yaml").read_text())
    if cfg.get("data", {}).get("stack_frames"):
        raise ValueError(f"{run} stacks frames: no DiT stage")
    n = len(cfg["adapter"]["groups"]) if cfg["train"].get("vae_per_group") else 1
    vaes = [WanVAE(device, channels=channels, **vae_shape(cfg), **kw) for _ in range(n)]
    load_weights(run, None, vaes, device)  # a frozen VAE's run has no vae weights: the pretrained one
    return vaes


def vae_shape(cfg: dict) -> dict:
    """The WanVAE arguments a run's config fixes; a field the run predates keeps WanVAE's default. channel_init too: a
    frozen part keeps its start, the vae file holds only the trained tensors."""
    keys = ("latent_channels", "channel_init", "decoder_attention", "decoder_resblocks")
    stack = {"stack": cfg["data"]["frame_stride"]} if cfg.get("data", {}).get("stack_frames") else {}
    return {k: cfg[k] for k in keys if k in cfg} | stack
