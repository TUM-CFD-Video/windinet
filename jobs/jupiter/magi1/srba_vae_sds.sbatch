#!/bin/bash
#SBATCH --job-name=ig_srba_vae_sds
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# SDS test for the single-frame SRBA VAE: finetune the D4 VAE (magi1_vae_srba_frames_d4) on the trimmed 93-frame
# dataset with score distillation from the frozen best one-step DiT (train_vae --sds-teacher: frames as (t, t + 10)
# pairs, the teacher denoises the target latent given the context latent). Same recipe otherwise; low lr (1e-5,
# no io multiplier) since it starts from a trained VAE. --sds-weight 0 is the control (same pairs, no SDS).
# Usage: sbatch jobs/jupiter/magi1/srba_vae_sds.sbatch <sds weight> <run name> [more train_vae options]
# DPA (the paper's anchor, diffusion-prior-anchoring): add --sds-mix 0.5 --sds-noise-floor
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET="${MAGI_DATASET:-srba}"  # srba: the 93-frame data; srba101: the old 101 frames
WEIGHT="$1"; NAME="$2"; shift 2
DATA=/e/project1/e-dev-2026d09-262/ig_work/datasets/2D_SRBA_OOOO/256x256_trimmed_93_frames/train.h5
CKPT_DIR="${MAGI1_SCRATCH}/magi1_vae_srba_sds_${NAME}"
mkdir -p "${CKPT_DIR}"
echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is) weight=${WEIGHT}"
launch_4gpu -m magi_finetuning.train.train_vae --data "${DATA}" \
    --train full --init zeros --decoder-extra-channels 16 --decoder-refine-channels 64 \
    --init-from "${MAGI1_SCRATCH}/magi1_vae_srba_frames_d4/vae_best.safetensors" \
    --recon-loss vrmse_per_channel --io-lr-mult 1 --lr 1e-5 --warmup 50 --clip 5 5 15 5 \
    --sds-weight "${WEIGHT}" --sds-teacher "${MAGI1_SCRATCH}/magi1_onestep_srba_s10_d4shock_vaed4_dirfix/full_best.safetensors" \
    --frames-per-sim 8 --steps 1000 --eval-every 250 --eval-samples 30 --eval-frame-step 5 --eval-at-start \
    --ckpt-dir "${CKPT_DIR}" --out "${MAGI1_OUTPUTS}/srba/vae_sds_${NAME}" --max-minutes 160 "$@"
touch_scratch
echo "end=$(date -Is)"
