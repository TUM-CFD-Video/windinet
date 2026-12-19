"""One-step models [N_in, N_out, stride] = [1, 1, s] on MAGI-1 (Harish's notation): one frame in, the frame s later
out, rolled out step by step (s = 10: 0 -> 10 -> ... -> 100, exactly the scored frames; s = 1: every frame).

Every frame is one latent frame, encoded alone as MAGI-1 encodes an image (data.encode_image: repeated 4x, the
VAE's temporal patch), with a single-frame VAE (train_vae.py --frames-per-sim). A pair is two chunks of ONE
latent frame each (chunk width 1): [clean latent of frame t | latent of frame t + s, to generate]. MAGI's
attention takes a token range per chunk, so many pairs are packed into one sequence, each attending only to
itself (pair_kv_range):

    chunk 2j     (frame t_j, clean context)      attends to its own tokens
    chunk 2j + 1 (frame t_j + s, being denoised) attends to chunks 2j and 2j + 1

The DiT's position encoding is rotary (relative), so a pair behaves the same at any place in the sequence. Each
chunk gets its own conditioning tokens (dit.Model with one scalar row per chunk): SRBA's Mach number and bubble
count, as gamma for Euler (dit.NamedScalarEmbedding), plus for --time-scalar the given frame's index / 100 (SRBA
frames 0..8 are all the bubbles at rest; only the time tells when the shock arrives).

Training (flow matching, t = 0 noise, t = 1 clean): the target chunk at MAGI's sd3-shifted t, the context chunk
at t in [1 - CLEAN_CHUNK_NOISE, 1] (slightly noised: at rollout the context is the model's own previous output);
loss = MSE of the velocity on the target chunks only.
Rollout: the given frame's latent, then per step a new chunk from noise, num_steps Euler steps with the context at
clean_t, and the result becomes the next context (latent-space autoregression, as MAGI's chunk-by-chunk generation).

History [H, 1, s] (history = H > 1): a "pair" is a group of H context chunks (frames t - (H-1) s, ..., t, oldest first)
and the target chunk; within a group every chunk attends to itself and the group's earlier chunks (MAGI's
block-causal attention), groups never see each other. Frames before the first are the first frame (SRBA: the
field at rest before the shock arrives). Contexts are (P, C, H, h, w); history = 1 is exactly the pair layout above.
"""
import torch

from magi_finetuning.dit import CLEAN_CHUNK_NOISE, time_schedule

LATENT_TOKENS = 256  # tokens per latent frame: 32 x 32 latent, 2 x 2 patches


def pair_kv_range(num_pairs: int, tokens: int = LATENT_TOKENS, device="cuda", history: int = 1) -> torch.Tensor:
    """((H+1) P, 2) token ranges: chunk i of group j (H contexts, then the target) sees the group's chunks 0..i. H = 1:
    the context chunk of pair j sees itself, the target chunk sees its pair."""
    size = history + 1
    j = torch.arange(num_pairs, device=device)[:, None]
    i = torch.arange(size, device=device)[None]
    start = (j * size * tokens).expand(-1, size)
    return torch.stack([start, (j * size + i + 1) * tokens], dim=-1).reshape(size * num_pairs, 2).to(torch.int32)


def interleave(context: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """context (P, C, H, h, w), target (P, C, 1, h, w) -> (1, C, (H+1) P, h, w): group 0 (its H contexts, oldest first,
    then its target), group 1, ..."""
    groups = torch.cat([context, target], dim=2).transpose(1, 2)  # (P, H + 1, C, h, w)
    # this memory layout (as the pair-only version had): randn_like(sequence) then draws the same noise as before
    return groups.flatten(0, 1).permute(1, 0, 2, 3)[None]


def targets_of(sequence: torch.Tensor, history: int = 1) -> torch.Tensor:
    """(1, C, (H+1) P, h, w) -> the target chunks (P, C, 1, h, w)."""
    return sequence[0, :, history::history + 1].permute(1, 0, 2, 3)[:, :, None]


def chunk_scalars(scalars: torch.Tensor, history: int = 1) -> torch.Tensor:
    """(P, n) per group -> ((H+1) P, n) per chunk (all chunks of a group share it)."""
    return scalars.repeat_interleave(history + 1, dim=0)


def sample_target_t(num_pairs: int, shift: float, device="cuda") -> torch.Tensor:
    """MAGI's sd3-shifted t per target chunk (t = 0 noise, 1 clean), as dit.sample_chunk_t without the sort."""
    u = torch.rand(num_pairs, device=device)
    return u / (shift - (shift - 1) * u)


def training_inputs(context, target, shift: float):
    """Packed noisy sequence for one micro-batch of P groups (latents already scaled; context (P, C, H, h, w)).
    Returns (noisy (1, C, (H+1) P, h, w), chunk_times (1, (H+1) P), clean (1, C, (H+1) P, h, w), noise)."""
    num_pairs, history = context.shape[0], context.shape[2]
    clean = interleave(context, target)
    context_t = 1 - CLEAN_CHUNK_NOISE * torch.rand(num_pairs, history, device=clean.device)  # H = 1: as before
    times = torch.cat([context_t, sample_target_t(num_pairs, shift, clean.device)[:, None]], dim=1).flatten()[None]
    noise = torch.randn_like(clean)
    tf = times[:, None, :, None, None]
    return tf * clean + (1 - tf) * noise, times, clean, noise


def onestep_loss(velocity, clean, noise, history: int = 1) -> torch.Tensor:
    """MSE of the velocity (target clean - noise) on the target chunks (the last of each group) only."""
    return (velocity.float() - (clean - noise))[:, :, history::history + 1].pow(2).mean()


@torch.no_grad()
def rollout(model, start_latents, scalars, num_steps_ahead: int, stride: int, num_steps: int = 4, shift: float = 5.0,
            clean_t: float = 0.9999, time_scalar: bool = False, start_frame: int = 0, use_autocast: bool = True,
            guide=None, guidance: float = 1.0, history: int = 1):
    """Many sims at once, one pair per sim in one packed sequence.
    guide: autoguidance, a weaker model with the same conditioning (e.g. an earlier checkpoint); the velocity is then
    v_guide + guidance * (v_model - v_guide) (guidance 1 = no guidance).
    start_latents (N, C, 1, h, w) scaled latents of the given frames; scalars (N, n) their conditioning (without
    the time scalar). history H > 1: the last H frames are the context, frames before the start = the start frame.
    Returns (N, C, num_steps_ahead, h, w): the latents of frames start + stride, + 2 stride, ..."""
    n = start_latents.shape[0]
    kv_range = pair_kv_range(n, device=start_latents.device, history=history)
    times = time_schedule(num_steps, shift, start_latents.device)
    context, generated = start_latents.expand(-1, -1, history, -1, -1), []  # (N, C, H, h, w)
    chunks = (history + 1) * n
    for k in range(num_steps_ahead):
        conditioning = scalars
        if time_scalar:  # the given frame's index / 100
            frame = torch.full((n, 1), (start_frame + k * stride) / 100.0, device=scalars.device)
            conditioning = torch.cat([scalars, frame], dim=1)
        per_chunk = chunk_scalars(conditioning, history)
        x = torch.randn_like(start_latents)
        for i in range(num_steps):
            chunk_times = torch.cat([torch.full((n, history), clean_t, device=x.device),
                                     times[i].expand(n)[:, None]], dim=1).flatten()[None]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_autocast):
                velocity = model(interleave(context, x), chunk_times, per_chunk, chunks, LATENT_TOKENS, kv_range)
                if guide is not None:
                    weak = guide(interleave(context, x), chunk_times, per_chunk, chunks, LATENT_TOKENS, kv_range)
                    velocity = weak.float() + guidance * (velocity.float() - weak.float())
            x = x + targets_of(velocity.float(), history) * (times[i + 1] - times[i])
        generated.append(x)
        context = torch.cat([context[:, :, 1:], x], dim=2)
    return torch.stack([g[:, :, 0] for g in generated], dim=2)
