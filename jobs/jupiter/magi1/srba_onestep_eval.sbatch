#!/bin/bash
#SBATCH --job-name=ig_srba_onestep_eval
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:20:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Test-set rollouts + videos of a one-step SRBA checkpoint (magi_finetuning/eval/onestep_eval.py).
# Usage: sbatch jobs/jupiter/magi1/srba_onestep_eval.sbatch <checkpoint .safetensors>   (about 10 min, ~50 core-h)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET="${MAGI_DATASET:-srba}"  # srba: the 93-frame data; srba101: the old 101 frames
CKPT="$1"; shift  # further options go to onestep_eval (e.g. --ensemble-y)
OUT="${MAGI1_OUTPUTS}/srba/onestep_eval/$(basename "$(dirname "${CKPT}")")_$(basename "${CKPT}" .safetensors)${EVAL_TAG:+_${EVAL_TAG}}"  # sbatch --export=ALL,EVAL_TAG=x: a separate folder
mkdir -p "${OUT}"
for shard in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.eval.onestep_eval --ckpt "${CKPT}" --out "${OUT}" \
        --shard ${shard} --num-shards 4 "$@" --video-sims \
        mach1.3_1bubble=005_Mas1.30_sb1_Ax0.0129_Ay0.0081_Ar0.0035_BxNaN_ByNaN_BrNaN_CxNaN_CyNaN_CrNaN_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN \
        mach1.7_3bubbles=143_Mas1.70_sb3_Ax0.0024_Ay0.0275_Ar0.0021_Bx0.0042_By0.0064_Br0.0021_Cx0.0106_Cy0.0222_Cr0.0021_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN \
        mach2.1_5bubbles=281_Mas2.10_sb5_Ax0.0042_Ay0.0281_Ar0.0031_Bx0.0075_By0.0123_Br0.0031_Cx0.0110_Cy0.0230_Cr0.0031_Dx0.0113_Dy0.0315_Dr0.0031_Ex0.0138_Ey0.0079_Er0.0031 \
        > "${MAGI1_LOGS}/srba_onestep_eval_${SLURM_JOB_ID}_shard${shard}.log" 2>&1 &
done
wait
python -m magi_finetuning.eval.onestep_eval --out "${OUT}" --report-only
echo "outputs: ${OUT}"
