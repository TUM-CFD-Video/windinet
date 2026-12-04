#!/bin/bash
#SBATCH --job-name=ig_euler_vae_frames
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Single-frame VAE for Euler (multi-quadrant, 256), for the one-step [1, 1, s] models: the SRBA single-frame recipe
# (srba_vae_frames.sbatch: released MAGI-1 weights, F3 design, no SDS, 2000 steps of 32 sims x 8 random frames)
# on Euler's data, statistics and default clip. Validation on frames 0, 5, ..., 100 of 30 val sims every 150 steps.
# Stops at --max-minutes with a resume state; resubmitting continues.
# Submit from the repo root: sbatch jobs/jupiter/magi1/euler_vae_frames.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET=euler

CKPT_DIR="${MAGI1_SCRATCH}/magi1_vae_euler_frames"
mkdir -p "${CKPT_DIR}"
echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
launch_4gpu -m magi_finetuning.train.train_vae \
    --train full --init zeros --decoder-extra-channels 16 --decoder-refine-channels 64 \
    --recon-loss vrmse_per_channel --io-lr-mult 20 --sds-weight 0 \
    --frames-per-sim 8 --steps 2000 --eval-every 150 --eval-samples 30 --eval-frame-step 5 --eval-at-start \
    --ckpt-dir "${CKPT_DIR}" --out "${MAGI1_OUTPUTS}/euler/vae_frames" \
    --max-minutes 225 --resume "$@"
touch_scratch
echo "end=$(date -Is)"
