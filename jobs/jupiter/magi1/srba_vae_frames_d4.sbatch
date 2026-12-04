#!/bin/bash
#SBATCH --job-name=ig_srba_vae_frames_d4
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# The single-frame SRBA VAE (srba_vae_frames.sbatch) finetuned further with SRBA's 8 symmetries of the square
# (--d4-shock: velocity in the shock's frame, channels never swapped, velocityY negated on reflections), so the
# one-step DiT can train with --d4-shock too. Starts from magi1_vae_srba_frames/vae_best.safetensors (same
# architecture and recipe); 4000 steps (about 2.8 h at 2.5 s / step). Validation in the data's orientation.
# Submit from the repo root: sbatch jobs/jupiter/magi1/srba_vae_frames_d4.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET="${MAGI_DATASET:-srba}"  # srba: the 93-frame data; srba101: the old 101 frames

CKPT_DIR="${MAGI1_SCRATCH}/magi1_vae_srba_frames_d4"
mkdir -p "${CKPT_DIR}"
echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
launch_4gpu -m magi_finetuning.train.train_vae \
    --train full --init zeros --decoder-extra-channels 16 --decoder-refine-channels 64 \
    --recon-loss vrmse_per_channel --io-lr-mult 20 --sds-weight 0 --clip 5 5 15 5 \
    --frames-per-sim 8 --steps 4000 --d4-shock \
    --init-from "${MAGI1_SCRATCH}/magi1_vae_srba_frames/vae_best.safetensors" --eval-every 150 --eval-samples 30 --eval-frame-step 5 --eval-at-start \
    --ckpt-dir "${CKPT_DIR}" --out "${MAGI1_OUTPUTS}/srba/vae_frames_d4" \
    --max-minutes 225 --resume "$@"
touch_scratch
echo "end=$(date -Is)"
