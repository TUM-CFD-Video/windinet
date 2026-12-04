#!/bin/bash
#SBATCH --job-name=ig_euler_onestep_eval
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=01:00:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Test-set rollouts + videos of a one-step Euler checkpoint (magi_finetuning/eval/onestep_eval.py).
# Usage: sbatch jobs/jupiter/magi1/euler_onestep_eval.sbatch <checkpoint .safetensors>   (500 sims: about 30 min, ~150 core-h)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET=euler
CKPT="$1"; shift  # further options go to onestep_eval (e.g. --ensemble-y)
OUT="${MAGI1_OUTPUTS}/euler/onestep_eval/$(basename "$(dirname "${CKPT}")")_$(basename "${CKPT}" .safetensors)"
mkdir -p "${OUT}"
for shard in 0 1 2 3; do
    CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.eval.onestep_eval --ckpt "${CKPT}" --out "${OUT}" \
        --shard ${shard} --num-shards 4 "$@" --video-stats "${MAGI1_OUTPUTS}/rollout_video_stats.json" --video-sims \
        gamma1.13=0000_gamma1.1299999952 gamma1.40=0250_gamma1.3999999762 gamma1.76=0450_gamma1.7599999905 \
        > "${MAGI1_LOGS}/euler_onestep_eval_${SLURM_JOB_ID}_shard${shard}.log" 2>&1 &
done
wait
python -m magi_finetuning.eval.onestep_eval --out "${OUT}" --report-only
echo "outputs: ${OUT}"
