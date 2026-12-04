#!/bin/bash
#SBATCH --job-name=ig_srba_vae_eval
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:20:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Single-frame SRBA VAE (magi1_vae_srba_frames, job 3015927) on the 60 SRBA test sims: every frame encoded alone and
# decoded, benchmark metrics on frames 10..90, and videos (truth | reconstruction | error) of one sim per Mach number
# (magi_finetuning/eval/srba_vae_eval.py). Expected about 10 min (about 50 core-h).
# Submit from the repo root: sbatch jobs/jupiter/magi1/srba_vae_eval.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET="${MAGI_DATASET:-srba}"  # srba: the 93-frame data; srba101: the old 101 frames

VAE="${MAGI1_SCRATCH}/magi1_vae_srba_frames/vae_best.safetensors"
OUT="${MAGI1_OUTPUTS}/srba/vae_frames/eval_test"
mkdir -p "${OUT}"
NUM_GPUS=$(nvidia-smi -L | wc -l)
echo "job=${SLURM_JOB_ID} node=$(hostname) gpus=${NUM_GPUS} start=$(date -Is)"
for shard in $(seq 0 $((NUM_GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.eval.srba_vae_eval --vae-ckpt "${VAE}" --out "${OUT}" \
        --video-sims \
            mach1.3_1bubble=005_Mas1.30_sb1_Ax0.0129_Ay0.0081_Ar0.0035_BxNaN_ByNaN_BrNaN_CxNaN_CyNaN_CrNaN_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN \
            mach1.7_3bubbles=143_Mas1.70_sb3_Ax0.0024_Ay0.0275_Ar0.0021_Bx0.0042_By0.0064_Br0.0021_Cx0.0106_Cy0.0222_Cr0.0021_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN \
            mach2.1_5bubbles=281_Mas2.10_sb5_Ax0.0042_Ay0.0281_Ar0.0031_Bx0.0075_By0.0123_Br0.0031_Cx0.0110_Cy0.0230_Cr0.0031_Dx0.0113_Dy0.0315_Dr0.0031_Ex0.0138_Ey0.0079_Er0.0031 \
        --shard "${shard}" --num-shards "${NUM_GPUS}" \
        > "${MAGI1_LOGS}/srba_vae_eval_${SLURM_JOB_ID}_shard${shard}.log" 2>&1 &
done
wait
python -m magi_finetuning.eval.srba_vae_eval --out "${OUT}" --report-only
echo "end=$(date -Is)"
