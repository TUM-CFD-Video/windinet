#!/bin/bash
#SBATCH --job-name=ig_srba_vae
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=01:35:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# VAE for 2D_SRBA_OOOO (MAGI_DATASET=srba), finetuned from the Euler VAE F3 (same recipe as F3: full finetune,
# per-field VRMSE loss + 50 H1 + 0.01 SDS, 20x learning rate on the channel layers, wide16 / refine64 decoder).
# Channels log(density), velocityX, velocityY, pressure; SRBA's own statistics, clip 5 / 5 / 15 / 5 std
# (velocityY has heavy tails: its 99.99th percentile is 14.6 std). 40 epochs over the 210 train sims = 263
# steps of 32 clips, lr 2e-5 (from trained weights), val VRMSE on the 30 val sims every 30 steps and once before
# the first step (F3 itself on SRBA). Expected about 75 min (about 360 core-h); stops at --max-minutes with a
# resume state, resubmitting continues. Submit from the repo root: sbatch jobs/jupiter/magi1/srba_vae.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET="${MAGI_DATASET:-srba}"  # srba: the 93-frame data; srba101: the old 101 frames

F3="${MAGI1_SCRATCH}/magi1_vae_F3_vrmse_loss_io_lr20_wide16_refine64_40epochs/vae_best.safetensors"
CKPT_DIR="${MAGI1_SCRATCH}/magi1_vae_srba_from_F3"
mkdir -p "${CKPT_DIR}"
echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
launch_4gpu -m magi_finetuning.train.train_vae \
    --train full --init-from "${F3}" --decoder-extra-channels 16 --decoder-refine-channels 64 \
    --recon-loss vrmse_per_channel --io-lr-mult 20 --sds-weight 0.01 --clip 5 5 15 5 \
    --epochs 40 --lr 2e-5 --warmup 30 --eval-every 30 --eval-samples 30 --eval-at-start \
    --ckpt-dir "${CKPT_DIR}" --out "${MAGI1_OUTPUTS}/srba/vae_from_F3" \
    --max-minutes 85 --resume "$@"
touch_scratch
echo "end=$(date -Is)"
