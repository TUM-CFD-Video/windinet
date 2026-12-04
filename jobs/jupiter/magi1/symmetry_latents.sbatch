#!/bin/bash
#SBATCH --job-name=ig_symmetry_latents
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=01:15:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# VAE latents of the 4,050 train-split sims under the 7 non-identity symmetries of the square
# (magi_finetuning/utils/precompute_latents.py --symmetry-root), one shard per GPU, then the completeness check that
# writes meta.json. The job fails (and jobs waiting on it never start) if a transform breaks the mass equation, if the
# encoding does not reproduce the existing cache, or if a file is missing. A resubmission skips what exists.
# Submit from the repo root: sbatch jobs/jupiter/magi1/symmetry_latents.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh

BASE="${MAGI1_SCRATCH}/magi1_latents_F3"
ROOT="${MAGI1_SCRATCH}/magi1_latents_F3_symmetries"
NUM_GPUS=$(nvidia-smi -L | wc -l)
echo "job=${SLURM_JOB_ID} node=$(hostname) gpus=${NUM_GPUS} start=$(date -Is)"
pids=()
for shard in $(seq 0 $((NUM_GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.utils.precompute_latents --out "${BASE}" --symmetry-root "${ROOT}" \
        --shard "${shard}" --num-shards "${NUM_GPUS}" > "${MAGI1_LOGS}/symmetry_latents_${SLURM_JOB_ID}_shard${shard}.log" 2>&1 &
    pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
(( failed )) && { echo "a shard failed: see ${MAGI1_LOGS}/symmetry_latents_${SLURM_JOB_ID}_shard*.log" >&2; exit 1; }
echo "encoding done=$(date -Is)"
python -m magi_finetuning.utils.precompute_latents --out "${BASE}" --symmetry-root "${ROOT}" --symmetry-meta
echo "end=$(date -Is)"
