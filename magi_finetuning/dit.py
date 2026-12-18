"""MAGI-1 4.5B DiT (official code) with the gamma embedding in the T5 slot, its flow matching, and sampling.

Flow matching as MAGI-1 defines it: t = 0 is noise, t = 1 clean, x_t = t * x + (1 - t) * noise, velocity
= x - noise, one timestep per chunk of 6 latent frames (24 frames).
Latent layout (data.build_latent_sequence): [ image | body latents (frames 1..F) | padding ]. The image
latent (frame 0) is the condition: kept clean in the input, never scored.

Training: all chunks in one forward pass, each at its own t, earlier chunks cleaner. With --clean-chunks some
samples start with clean chunks (MAGI-1's video-continuation task, report sec. 2.2.3: up to 5% noise on them,
no loss on them), as often as the windowed sampler meets finished chunks (sample_num_clean_chunks).

Sampling (rollout), MAGI-1's pipeline (video_generate.py generate_sequences): up to `window` chunks are
denoised at once, each num_steps / window Euler steps further than the next; a new chunk starts from pure
noise (t = 0) whenever the oldest one in the window is finished (t = 1), and finished chunks are fed back as
clean context (block-causal attention lets chunk k see chunks 0..k). window = 1 is one chunk at a time. In
chunk 0 the first latent frame is overwritten with the clean image latent before every step (MAGI-1's
image-to-video "prefix inpainting", video_generate.py try_pad_prefix_video).
"""

import functools
import json
import math

import torch
import torch.nn as nn
from inference.common import MagiConfig
from inference.model.dit import get_dit
from peft import LoraConfig, inject_adapter_in_model
from safetensors.torch import load_file
from torch.utils.checkpoint import checkpoint

from magi_finetuning.settings import CHUNK_WIDTH, CKPT, LORA_TARGETS, MAGI_CONFIG, SAMPLER_WINDOW
from windinet.config import ScalarConditioningConfig
from windinet.scalar_embeddings import ScalarEmbedding


# ---------------------------------------------------------------- model


def load_magi_config():
    """MAGI-1 4.5B config, pointed at our weights, without context parallelism."""
    cfg = MagiConfig.from_json(str(MAGI_CONFIG))
    cfg.runtime_config.load = str(CKPT / "magi" / "4.5B_base")
    cfg.engine_config.cp_strategy = "none"
    return cfg


def load_dit():
    """MAGI's own config + get_dit (loads weights, fp32 promotion, eval()). Returns (dit, config)."""
    cfg = load_magi_config()
    # eval() stays on during training: MAGI's only train-mode behaviour is T5 caption dropout,
    # which breaks on 4 scalar tokens (the DiT has no dropout layers).
    return get_dit(cfg), cfg


# Small MAGI-1 DiTs trained from random init: the same code and block design as the 4.5B (sandwich post-norms,
# softcapped gates, q/k norms, learnable 3D RoPE, self- + cross-attention per block), smaller config.
#   s12x768: 118.4M, as the 122M Wan that matched the finetuned 1.4B on SRBA (12 blocks, width 768). 6 heads of
#   128: head_dim (and so the RoPE layout) as the 4.5B; all heads with their own K/V (the 4.5B shares each K/V
#   among 3 heads). The conditioning tokens enter at width 768 instead of T5's 4096 (caption_channels).
SMALL_DITS = {
    "s12x768": dict(num_layers=12, hidden_size=768, ffn_hidden_size=3072, num_attention_heads=6, num_query_groups=6,
                    kv_channels=128, caption_channels=768),
}


def small_dit_config(arch: str):
    """The 4.5B MagiConfig with the SMALL_DITS[arch] model config."""
    if arch not in SMALL_DITS:
        raise ValueError(f"unknown DiT architecture {arch!r}; known: {sorted(SMALL_DITS)}")
    cfg = load_magi_config()
    for key, value in SMALL_DITS[arch].items():
        setattr(cfg.model_config, key, value)
    return cfg


def init_from_scratch(dit) -> None:
    """Random init of a MAGI-1 DiT, whose inference code has none (several weights are torch.empty). DiT's recipe
    (Peebles & Xie 2023): xavier-uniform linears with zero bias, N(0, 0.02) for the timestep MLP and the null
    caption, and zeros where it makes the model start simple:
      - every block's gate layer (ada_modulate_layer): gates 0, so attention and MLP add LayerNorm(0) = bias = 0
        and every block starts as the identity (adaLN-Zero);
      - the final linear: the predicted velocity starts at 0.
    LayerNorms start at gain 1, bias 0 (MAGI's FusedLayerNorm stores the gain minus 1). The RoPE frequency bands
    keep MAGI's defaults. Raises if any parameter is left out."""
    from inference.model.dit.dit_module import FusedLayerNorm

    done = set()

    def mark(*params):
        done.update(id(p) for p in params if p is not None)

    with torch.no_grad():
        for module in dit.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
                mark(module.weight, module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
                mark(module.weight, module.bias)
            elif isinstance(module, FusedLayerNorm):
                (nn.init.zeros_ if module.zero_centered_gamma else nn.init.ones_)(module.weight)
                nn.init.zeros_(module.bias)
                mark(module.weight, module.bias)
        weight = dit.x_embedder.weight  # patch embedding as a linear layer (DiT)
        nn.init.xavier_uniform_(weight.view(weight.shape[0], -1))
        for linear in (dit.t_embedder.mlp[0], dit.t_embedder.mlp[2]):
            nn.init.normal_(linear.weight, std=0.02)
        nn.init.normal_(dit.y_embedder.null_caption_embedding, std=0.02)
        for layer in dit.videodit_blocks.layers:
            nn.init.zeros_(layer.ada_modulate_layer.proj[0].weight)
            nn.init.zeros_(layer.ada_modulate_layer.proj[0].bias)
        nn.init.zeros_(dit.final_linear.linear.weight)
        mark(weight, dit.y_embedder.null_caption_embedding, dit.rope.bands)
    missing = [name for name, p in dit.named_parameters() if id(p) not in done]
    if missing:
        raise RuntimeError(f"init_from_scratch: no init for {missing[:5]}")


def build_dit(arch: str | None = None):
    """(dit, magi_config): the released 4.5B (load_dit) for arch None, else the SMALL_DITS[arch] architecture from
    random init (init_from_scratch), fp32 master weights, eval() as load_dit."""
    if arch is None:
        return load_dit()
    from inference.model.dit.dit_model import VideoDiTModel

    cfg = small_dit_config(arch)
    with torch.device("cuda"):
        dit = VideoDiTModel(config=cfg)
    dit = dit.float().eval()
    init_from_scratch(dit)
    return dit, cfg


def enable_gradient_checkpointing(dit, num_layers: int | None = None) -> None:
    """Recompute the first num_layers transformer layers (None = all 34) in backward instead of storing their
    activations. Fewer recomputed layers = less compute per step (all 34: about +1/3) but more memory: every
    layer left out keeps its activations until backward (measured by tests/test_speed.py)."""
    layers = list(dit.videodit_blocks.layers)
    num_layers = len(layers) if num_layers is None else num_layers
    if not 0 <= num_layers <= len(layers):
        raise ValueError(f"checkpoint layers must be in 0..{len(layers)}, got {num_layers}")
    for layer in layers[:num_layers]:
        layer.forward = lambda *a, _f=layer.forward, **k: checkpoint(_f, *a, use_reentrant=False, **k)


def set_fp32_matmul(tf32: bool) -> None:
    """MAGI-1 runs a few matmuls in fp32 on purpose (each layer's attention output projection,
    dit_module.attn_linear_proj, ~16% of the layer FLOPs; the embedders; the final linear). In true fp32
    (PyTorch's default) they run ~15x slower than bf16 on Hopper. tf32=True runs them on tensor cores with
    10 mantissa bits: still more precise than the bf16 everything else uses, but not bit-identical to before."""
    torch.backends.cuda.matmul.allow_tf32 = tf32  # PyTorch's default is False: tf32=False changes nothing


def compile_layers(dit) -> None:
    """torch.compile the attention-free parts of every transformer layer, where MAGI-1 runs many small
    unfused ops (fp32 LayerNorms, rotary, softcap gating, the gather in compat._range_mod, dtype casts):
      - attention.get_q / get_kv / get_xqkv: q/k/v projections + their LayerNorms + rotary;
      - layer.attn_post_process: output projection, gating, MLP, post-norms, residuals.
    The two attention calls themselves stay eager: they are already FlashAttention (SDPA), and they read
    numpy ranges / cu_seqlens lists that would graph-break or bake data into the graph.
    One compiled function per piece, shared by all 34 layers: the layer is an argument, and dynamo inlines
    nn.Modules (parameters become graph inputs), so the layers reuse one graph instead of compiling 34 times.
    dynamic=False: training shapes are fixed by --frames. Training only (the sampler's shapes change per
    window stage, which would recompile)."""
    from inference.model.dit.dit_module import FullyParallelAttention, TransformerLayer

    torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 64)  # safety: never fall back to eager
    post = torch.compile(TransformerLayer.attn_post_process, dynamic=False)
    pieces = {name: torch.compile(getattr(FullyParallelAttention, name), dynamic=False)
              for name in ("get_q", "get_kv", "get_xqkv")}
    for layer in dit.videodit_blocks.layers:
        layer.attn_post_process = functools.partial(post, layer)
        for name, fn in pieces.items():
            setattr(layer.self_attention, name, functools.partial(fn, layer.self_attention))


def gamma_embedding():
    return ScalarEmbedding(ScalarConditioningConfig(
        enabled=True, scalar_names=["gamma"], scalar_ranges={"gamma": (1.0, 2.0)}, embedding_dim=4096,
    )).cuda()


class NamedScalarEmbedding(ScalarEmbedding):
    """ScalarEmbedding for several scalars (SRBA: Mach number, bubble count, ...) that knows which is which.

    The plain ScalarEmbedding runs every scalar through ONE shared MLP, so a scalar's tokens depend only on its
    value normalized to [0, 1], and the DiT's cross-attention sees the conditioning tokens as an unordered set.
    With two scalars, (Mach 1.3, 5 bubbles) and (Mach 2.1, 1 bubble) both give the set {f(0), f(1)}: the same
    condition. Here each scalar's Fourier features get a one-hot of its index appended before the MLP, so the
    same value of different scalars gives different tokens. (One scalar, Euler's gamma: gamma_embedding, unchanged.)
    """

    def __init__(self, config: ScalarConditioningConfig, time_features: int = 0):
        super().__init__(config)
        first = self.mlp[0]
        self.mlp[0] = nn.Linear(first.in_features + self.num_scalars + 2 * time_features, first.out_features)
        nn.init.normal_(self.mlp[0].weight, std=0.02)  # as ScalarEmbedding._init_weights
        nn.init.zeros_(self.mlp[0].bias)
        self.register_buffer("identity", torch.eye(self.num_scalars))
        # time_features > 0: the "frame" scalar (frame index / 100) also gets its own sin/cos features, periods from
        # 200 frames down to 2 frames (geometric), so neighbouring frames (0.00 vs 0.01 / 0.02) are far apart. The
        # shared Fourier features peak at 8 cycles per unit (frames 0 and 2: ~1 rad apart). Other rows get zeros.
        self.time_row = config.scalar_names.index("frame") if time_features else None
        self.register_buffer("time_frequencies", torch.logspace(math.log10(0.5), math.log10(50.0), time_features)
                             if time_features else torch.zeros(0))

    def forward(self, scalars: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=scalars.device.type, enabled=False):  # fp32, see ScalarEmbedding.forward
            batch_size = scalars.shape[0]
            features = self.fourier(self.normalize(scalars)).float()  # (B, n, 2F)
            parts = [features, self.identity.float().expand(batch_size, -1, -1)]
            if self.time_row is not None:
                t = self.normalize(scalars)[:, self.time_row, None].float()
                phase = 2 * math.pi * t * self.time_frequencies.float()  # (B, T)
                rows = torch.zeros(batch_size, self.num_scalars, 2 * phase.shape[1], device=scalars.device)
                rows[:, self.time_row] = torch.cat([phase.sin(), phase.cos()], dim=-1)
                parts.append(rows)
            features = torch.cat(parts, dim=-1)
            embeddings = self.mlp(features.to(self.mlp[0].weight.dtype))
            return embeddings.view(batch_size, self.num_scalars * self.config.num_tokens_per_scalar,
                                   self.config.embedding_dim)


def scalar_embedding(names, ranges: dict, time_features: int = 0, device="cuda", embedding_dim: int = 4096):
    """The conditioning embedding for these scalars: Euler's gamma alone -> gamma_embedding (as every Euler
    checkpoint), several -> NamedScalarEmbedding (datasets.DatasetSpec.scalars / scalar_ranges).
    embedding_dim: the DiT's caption_channels (4096, T5's width, for the 4.5B; SMALL_DITS set their own)."""
    if tuple(names) == ("gamma",):
        if embedding_dim != 4096:
            raise ValueError("gamma_embedding is 4096 wide (the 4.5B's T5 slot)")
        return gamma_embedding().to(device)
    return NamedScalarEmbedding(ScalarConditioningConfig(
        enabled=True, scalar_names=list(names), scalar_ranges={n: tuple(ranges[n]) for n in names},
        embedding_dim=embedding_dim,
    ), time_features).to(device)


class Model(nn.Module):
    """DiT + scalar embedding as one module so DDP syncs both."""

    def __init__(self, dit, scalar_emb):
        super().__init__()
        self.dit, self.scalar_emb = dit, scalar_emb

    def forward(self, x, t, gamma, n_chunks, tok_per_chunk, kv_range=None):
        """gamma: the conditioning scalars, (1, n) for the whole sequence or (n_chunks, n) one row per chunk
        (packed one-step pairs, magi_finetuning/onestep.py). kv_range: (n_chunks, 2) token range each chunk
        attends to; default block-causal."""
        if gamma.shape[0] == n_chunks:  # each chunk its own conditioning tokens (MAGI's per-chunk T5 slot)
            y = self.scalar_emb(gamma)[:, None]
        else:
            y = self.scalar_emb(gamma)[:, None].expand(n_chunks, 1, -1, -1)  # (chunks, 1, L, 4096): T5 slot
        mask = torch.ones(n_chunks, 1, y.shape[2], device=x.device)
        if kv_range is None:  # block-causal: chunk i attends to chunks 0..i (MAGI's generate_default_kvrange layout)
            kv_range = torch.tensor([[0, (i + 1) * tok_per_chunk] for i in range(n_chunks)], device=x.device,
                                    dtype=torch.int32)
        return self.dit(x, t, y, caption_dropout_mask=torch.zeros(1, dtype=torch.bool, device=x.device),
                        xattn_mask=mask, kv_range=kv_range, inference_params=None,
                        range_num=n_chunks, denoising_range_num=n_chunks, slice_point=0, fwd_extra_1st_chunk=False)


# ---------------------------------------------------------------- flow matching (training)


CLEAN_CHUNK_NOISE = 0.05  # clean context chunks get up to 5% noise against exposure bias (MAGI-1 report sec. 2.2.3)


def sample_num_clean_chunks(n_chunks: int, window: int = SAMPLER_WINDOW) -> int:
    """How many leading chunks are clean context in one training sample, drawn as often as the windowed
    sampler (rollout) meets each count: of its n_chunks + window - 1 stages, the first `window` have no
    finished chunk, then one more chunk is finished per stage. 5 chunks, window 4: 0 clean in 4 of the 8
    stages, 1, 2, 3 and 4 clean in one stage each.
    Drawn on the GPU like the noise: the CPU generator is also used by the DataLoader when a resumed job
    creates its iterator, which would shift every later draw (resume would no longer be exact)."""
    stage = int(torch.randint(n_chunks + window - 1, (), device="cuda"))
    return max(0, stage - window + 1)


def sample_chunk_t(n_chunks: int, shift: float, num_clean: int = 0) -> torch.Tensor:
    """(1, n_chunks): MAGI's sd3-shifted t, sorted so earlier chunks are cleaner. The first num_clean chunks
    are clean context: t in [1 - CLEAN_CHUNK_NOISE, 1]."""
    u = torch.rand(1, n_chunks - num_clean, device="cuda")
    noisy = (u / (shift - (shift - 1) * u)).sort(dim=1, descending=True).values
    if num_clean == 0:
        return noisy
    clean = 1 - CLEAN_CHUNK_NOISE * torch.rand(1, num_clean, device="cuda")
    return torch.cat([clean, noisy], dim=1)


def add_noise(x1, t, noise):
    """x_t = t * x1 + (1 - t) * noise, with each chunk's own t."""
    tf = t.repeat_interleave(CHUNK_WIDTH, dim=1)[:, None, :, None, None]
    return tf * x1 + (1 - tf) * noise


def keep_image_clean(x, latents):
    """Overwrite latent frame 0 with the clean image latent (MAGI-1's image-to-video prefix inpainting)."""
    x = x.clone()
    x[:, :, :1] = latents[:, :, :1]
    return x


def velocity_loss(v, x1, noise, num_body: int, num_clean: int = 0, channel_weight=None):
    """MSE of the predicted velocity on the body latents (frames 1..F) of the noisy chunks only: not the
    given image latent (frame 0), not the padding, not the first num_clean chunks (clean context).
    channel_weight (1, C, 1, 1, 1): per-channel weights of the squared error (LatentPrior.loss_weight)."""
    body = slice(max(1, num_clean * CHUNK_WIDTH), 1 + num_body)
    squared_error = (v.float() - (x1 - noise))[:, :, body].pow(2)
    if channel_weight is not None:
        squared_error = squared_error * channel_weight
    return squared_error.mean()


class LatentPrior:
    """Flow matching in the standardized latent space z' = (z - mean_c) / std_c, written in the DiT's own space.

    Today every latent channel gets unit noise, although the channels' std ranges from 0.35 to 1.0 and their means
    reach +-1.3 (DiT space, F3 VAE): a weak channel is covered by the noise long before a strong one, and all share
    one loss scale. In the standardized space every channel has mean 0 and the same std, so all channels have the
    same signal-to-noise ratio at a given t. Because z = std_c z' + mean_c is affine per channel, this is exactly
    the old model with two changes, and needs no change to the network or its inputs:

        noise        mean_c + std_c * eps      instead of eps  (training: add_noise's noise; sampling: where chunks start)
        loss         squared velocity error / std_c^2          (the MSE of the standardized space)

    std_c is the channel's std divided by the RMS over the channels, so the average noise level stays 1 and only the
    balance between the channels changes; the loss weights are scaled to mean 1 so the logged loss stays comparable
    in size. Subtracting something the model is given anyway (the frame-0 latent) would change neither the noise
    nor the loss: only the scale of the noise relative to the signal changes the problem.

    stats_file: <latents>/stats.json of utils/precompute_latents.py (per-channel mean / std of the train split's
    video latents 1..25, unscaled). A model trained with a prior must be sampled with the same one (evaluate.py
    reads it from the run's args.yaml)."""

    def __init__(self, stats_file: str, scale: float, device="cuda"):
        stats = json.loads(open(stats_file).read())
        shape = (1, -1, 1, 1, 1)
        std = torch.tensor(stats["std"], dtype=torch.float32, device=device) * scale
        self.mean = (torch.tensor(stats["mean"], dtype=torch.float32, device=device) * scale).view(shape)
        self.std = (std / std.pow(2).mean().sqrt()).view(shape)
        self.loss_weight = self.std.pow(-2) / self.std.pow(-2).mean()

    def noise(self, eps: torch.Tensor) -> torch.Tensor:
        """Standard normal eps (1, C, T, h, w) -> the prior's noise."""
        return self.mean + self.std * eps


# ---------------------------------------------------------------- sampling (evaluation)


def time_schedule(num_steps: int, shift: float, device) -> torch.Tensor:
    """num_steps + 1 times from 0 to 1, crowded toward the noisy end. MAGI-1's sd3 schedule, the same
    shift as training's timestep sampling (sample_chunk_t)."""
    u = torch.linspace(0, 1, num_steps + 1, device=device)
    return u / (shift - (shift - 1) * u)


@torch.no_grad()
def rollout(model, image_latent, gamma, num_chunks: int, tokens_per_chunk: int, num_steps: int = 64,
            shift: float = 3.0, clean_t: float = 0.9999, window: int = SAMPLER_WINDOW, use_autocast: bool = False,
            prior=None):
    """image_latent: (1, 16, 1, h, w) clean latent of frame 0 (already scaled).
    Returns all generated latents (1, 16, 6 * num_chunks, h, w); latent 0 is the image itself.
    prior: the LatentPrior the model was trained with (None: standard normal noise).

    Stage s (of num_chunks + window - 1) starts chunk s (if any) from noise and runs num_steps / window Euler
    steps on every unfinished chunk k <= s, chunk k being at step (s - k) * steps_per_stage + i. Window 4,
    64 steps: the newest chunk is at t 0 -> 0.10 while the one before is at 0.10 -> 0.25, then 0.25 -> 0.5
    and 0.5 -> 1 (the staircase training sees); older chunks are finished, clean context."""
    if num_steps % window:
        raise ValueError(f"num_steps ({num_steps}) must be a multiple of window ({window})")
    steps_per_stage = num_steps // window
    times = time_schedule(num_steps, shift, image_latent.device)
    chunk_shape = image_latent.shape[:2] + (CHUNK_WIDTH,) + image_latent.shape[3:]
    chunks = []  # every chunk started so far, finished or not

    for stage in range(num_chunks + window - 1):
        if stage < num_chunks:
            eps = torch.randn(chunk_shape, device=image_latent.device)
            chunks.append(eps if prior is None else prior.noise(eps))  # the noise the model was trained with
        first_active = max(0, stage - window + 1)  # chunks before it are finished
        active = range(first_active, len(chunks))
        for i in range(steps_per_stage):
            chunks[0][:, :, :1] = image_latent  # the given frame 0 stays clean (also as context)
            steps = torch.tensor([(stage - k) * steps_per_stage + i for k in active], device=image_latent.device)
            chunk_times = torch.full((1, len(chunks)), clean_t, device=image_latent.device)  # finished: clean
            chunk_times[0, first_active:] = times[steps]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                velocity = model(torch.cat(chunks, dim=2), chunk_times, gamma, len(chunks), tokens_per_chunk)
            for k, step in zip(active, steps):
                v = velocity[:, :, k * CHUNK_WIDTH:(k + 1) * CHUNK_WIDTH].float()
                chunks[k] = chunks[k] + v * (times[step + 1] - times[step])
    chunks[0][:, :, :1] = image_latent

    return torch.cat(chunks, dim=2)


# ---------------------------------------------------------------- loading a trained DiT (train_lora.py / train_full.py checkpoints)


def load_trained_dit(checkpoint: str, scalars=None, arch: str | None = None):
    """DiT + gamma embedding from a train_lora.py or train_full.py checkpoint (type detected from its keys).
    scalars: (names, ranges) of the conditioning embedding (default Euler's gamma; one-step SRBA runs record
    theirs in args.yaml next to the checkpoints). arch: a SMALL_DITS architecture trained from scratch (the run's
    args.yaml "arch"); None: the 4.5B.

    Returns (model, magi_config, is_full_finetune).
    """
    state = load_file(checkpoint)
    is_lora = any("lora_" in name for name in state)
    dit, magi_config = build_dit(arch)

    if is_lora:
        # Rank from the saved adapter shapes, so it always matches the run.
        rank = next(t.shape[0] for name, t in state.items() if "lora_A" in name)
        inject_adapter_in_model(LoraConfig(r=rank, lora_alpha=rank, target_modules=LORA_TARGETS), dit)
    else:
        dit = dit.float()  # full-FT checkpoints hold every weight; compute runs under bf16 autocast

    width = magi_config.model_config.caption_channels
    model = Model(dit, gamma_embedding() if scalars is None else scalar_embedding(*scalars, embedding_dim=width))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"{checkpoint}: weights the model doesn't have: {unexpected[:5]}")
    # Trainers save parameters only; buffers (e.g. the gamma embedding's fixed range and Fourier
    # frequencies) are rebuilt from the config, so only missing *parameters* are an error.
    parameter_names = {name for name, _ in model.named_parameters()}
    missing = [name for name in missing if name in parameter_names]
    if is_lora:  # only adapters + gamma embedding are saved; everything else is the released weights
        missing = [name for name in missing if "lora_" in name or name.startswith("scalar_emb")]
    if missing:
        raise ValueError(f"{checkpoint}: trained weights missing: {missing[:5]}")

    model.cuda().eval().requires_grad_(False)
    return model, magi_config, not is_lora
