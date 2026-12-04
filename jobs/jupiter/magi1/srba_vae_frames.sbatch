#!/bin/bash
#SBATCH --job-name=ig_srba_vae_frames
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=04:00:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Single-frame VAE for 2D_SRBA_OOOO, for the one-step [1, 1, s] models (one frame in, one frame out): every frame
# encoded alone as MAGI-1 encodes an image (repeated 4x -> one latent frame). Released MAGI-1 weights with the F3
# design (architecture, not checkpoint): wide16 / refine64 decoder, per-field VRMSE + 50 H1 loss, 20x learning rate
# on the channel layers, pressure channel zero-initialized, lr 5e-5 warmup 200 cosine to 1e-6; no SDS (its teacher
# is the video DiT). SRBA in Euler's (x, y) layout, channels log(density), velocityX, velocityY, pressure, SRBA's
# statistics, clip 5 / 5 / 15 / 5 std. 2000 steps of 32 sims x 8 random frames (256 frames per step, about 24
# passes over the 21,000 train frames); validation on frames 0, 5, ..., 100 of the 30 val sims every 150 steps.
# Stops at --max-minutes with a resume state; resubmitting continues.
# Submit from the repo root: sbatch jobs/jupiter/magi1/srba_vae_frames.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET="${MAGI_DATASET:-srba}"  # srba: the 93-frame data; srba101: the old 101 frames

CKPT_DIR="${MAGI1_SCRATCH}/magi1_vae_srba_frames"
mkdir -p "${CKPT_DIR}"
echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
launch_4gpu -m magi_finetuning.train.train_vae \
    --train full --init zeros --decoder-extra-channels 16 --decoder-refine-channels 64 \
    --recon-loss vrmse_per_channel --io-lr-mult 20 --sds-weight 0 --clip 5 5 15 5 \
    --frames-per-sim 8 --steps 2000 --eval-every 150 --eval-samples 30 --eval-frame-step 5 --eval-at-start \
    --ckpt-dir "${CKPT_DIR}" --out "${MAGI1_OUTPUTS}/srba/vae_frames" \
    --max-minutes 225 --resume "$@"
touch_scratch
echo "end=$(date -Is)"
