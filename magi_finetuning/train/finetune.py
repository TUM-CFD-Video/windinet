"""DiT training entry point: LoRA (train_lora.py) or, with --full-finetune, every weight (train_full.py).
Run from the repo root as a module, env active (normally through jobs/jupiter/magi1/*.sbatch):

    accelerate launch --multi_gpu --num_processes 4 -m magi_finetuning.train.finetune --vae-ckpt <vae>       # LoRA
    accelerate launch ... -m magi_finetuning.train.finetune --full-finetune --ckpt-dir <scratch> ...       # full
"""

import argparse

from magi_finetuning.settings import DEFAULT_FRAMES, OUTPUTS, TRAIN_DATA


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default=TRAIN_DATA, help="train.h5; training uses its fixed train split only")
    p.add_argument("--out", default=str(OUTPUTS / "finetune"), help="args and small files (on SCRATCH)")
    p.add_argument("--frames", type=int, default=DEFAULT_FRAMES,
                   help="frames to generate after the given frame 0: 1..F (100 = Weihao; 96 also works)")
    p.add_argument("--max-samples", type=int, default=None, help="train on ~N sims of the train split, spread over all gammas")
    p.add_argument("--steps", type=int, default=1000)
    p.add_argument("--shift", type=float, default=3.0, help="MAGI's sd3 timestep shift (t=0 noise, t=1 clean)")
    p.add_argument("--clean-chunks", action="store_true",
                   help="MAGI-1's video-continuation samples: some samples start with clean chunks (up to 5%% noise, "
                        "no loss), as often as the windowed sampler meets them (dit.sample_num_clean_chunks)")
    p.add_argument("--context-noise", type=float, default=0.0,
                   help="full FT, needs --clean-chunks: the clean context chunks get additive noise "
                        "sigma * std(z) * eps, sigma ~ U(0, this) per sample, while their timestep stays at "
                        "inference's clean_t (the model is told they are finished, as at rollout); latent 0 "
                        "and the targets stay clean (train_full.make_noisy_input). 0 = off")
    p.add_argument("--save-every", type=int, default=250)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--vae-ckpt", default=None, help="adapted VAE from magi_finetuning/train/train_vae.py (default: released VAE)")
    p.add_argument("--lr", type=float, default=None,
                   help="peak learning rate (cosine to settings.FULL_FT eta_min for full FT). Default: 1e-4 for LoRA, "
                        "settings.FULL_FT['lr'] (1e-5) for full FT")
    p.add_argument("--warmup", type=int, default=None,
                   help="linear warmup steps. Default: 50 for LoRA, settings.FULL_FT['warmup'] (0) for full FT")
    p.add_argument("--lr-min", type=float, default=None,
                   help="full FT: end of the cosine schedule (default settings.FULL_FT['eta_min'], 1e-8)")
    # LoRA only (full FT uses settings.FULL_FT instead)
    p.add_argument("--grad-accum", type=int, default=None, help="default: 32 / number of GPUs (effective batch 32)")
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--ckpt-dir", default=None,
                   help="checkpoints (SCRATCH). Full FT: required unless --no-save, never under home/IG_work. "
                        "LoRA: optional, default <out>/checkpoints")
    # full finetuning only
    p.add_argument("--full-finetune", action="store_true", help="train all DiT weights + gamma embedding")
    p.add_argument("--no-save", action="store_true", help="write no checkpoints (smoke runs)")
    p.add_argument("--save-optimizer", action="store_true", help="also save the 8-bit optimizer state")
    p.add_argument("--max-minutes", type=float, default=None, help="stop cleanly after this wall time")
    p.add_argument("--resume", action="store_true",
                   help="full FT: continue from <ckpt-dir>/resume.pt if it exists (otherwise start fresh)")
    p.add_argument("--init-from", default=None,
                   help="full FT: a new run (step 0, fresh optimizer and lr schedule) from another run's weights: "
                        "its resume.pt (fp32) or a full_stepNNNNNN.safetensors (bf16). Ignored once this run's "
                        "own resume.pt exists (later jobs of the chain continue it)")
    # speed (full FT): defaults = the behaviour of every run before 2026-11-10
    p.add_argument("--tf32", action="store_true",
                   help="full FT: MAGI's fp32 matmuls (attention output projection etc.) on TF32 tensor cores (dit.set_fp32_matmul)")
    p.add_argument("--compile", action="store_true",
                   help="full FT: torch.compile the attention-free parts of every layer (dit.compile_layers)")
    p.add_argument("--checkpoint-layers", type=int, default=None,
                   help="full FT: recompute only the first N of the 34 layers in backward (default: all; fewer = "
                        "faster, more memory)")
    p.add_argument("--latents", default=None,
                   help="full FT: folder of pre-computed latents (utils/precompute_latents.py, e.g. "
                        "$SCRATCH/magi1_latents_F3): training reads them instead of encoding every sample with the "
                        "VAE. Same data order; needs --frames 100 and the VAE they were encoded with")
    p.add_argument("--latent-symmetries", default=None, metavar="DIR",
                   help="full FT, with --latents: folder of utils/precompute_latents.py --symmetry-root. Every sample "
                        "is read in one of the 8 orientations of the square (flips, x and y swapped), which are all "
                        "solutions of the Euler equations: 8 valid versions of every sim (data.CachedLatents)")
    p.add_argument("--latent-prior", default=None, metavar="STATS_JSON",
                   help="full FT: flow matching in the standardized latent space (dit.LatentPrior): noise with the "
                        "latents' per-channel mean and std, loss / std^2. The file is <latents>/stats.json of "
                        "utils/precompute_latents.py; evaluation reads it back from the run's args.yaml")
    p.add_argument("--inference-kv-range", choices=["block_causal", "noise2clean"], default="block_causal",
                   help="recorded for sampling: cross-chunk attention at inference (training is block-causal)")
    args = p.parse_args()
    from magi_finetuning.settings import FULL_FT
    if args.lr is None:
        args.lr = FULL_FT["lr"] if args.full_finetune else 1e-4
    if args.warmup is None:
        args.warmup = FULL_FT["warmup"] if args.full_finetune else 50
    if args.lr_min is None:
        args.lr_min = FULL_FT["eta_min"]
    if args.context_noise and not (args.full_finetune and args.clean_chunks):
        raise ValueError("--context-noise needs --full-finetune and --clean-chunks (it noises the clean context chunks)")
    if args.latent_symmetries and not args.latents:
        raise ValueError("--latent-symmetries needs --latents (the orientation as stored comes from there)")
    if not args.full_finetune and (args.tf32 or args.compile or args.checkpoint_layers is not None or args.latents
                                   or args.latent_prior):
        raise ValueError("--tf32, --compile, --checkpoint-layers, --latents and --latent-prior are full-FT options")
    if args.full_finetune and args.warmup >= args.steps:
        raise ValueError("--warmup must be shorter than --steps")
    if args.frames % 4 or not 4 <= args.frames <= 100:
        raise ValueError("--frames must be a multiple of 4 (the VAE's time patch) between 4 and 100")
    return args


def main():
    args = parse_args()
    if args.full_finetune:
        from magi_finetuning.train.train_full import run
    else:
        from magi_finetuning.train.train_lora import run
    run(args)


if __name__ == "__main__":
    main()
