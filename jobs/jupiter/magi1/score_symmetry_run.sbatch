#!/bin/bash
#SBATCH --job-name=ig_score_symmetry_run
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:17:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Readout of the run trained on the 8 symmetries (full_24000_plus6000_lr2e-6_d4aug_on_F3), 4 steps, shift 5, with
# magi_finetuning/eval/sampling_sweep.py: the 31 test sims (one sample, every orientation alone, the means, the
# sharper variants; videos of 4 sims) and 60 train + 60 val sims, each against the +10,000 model it started from
# (scored on the same sims in diagnostics/sampling_sweep/run10k_step10000). Expected about 10 min (about 50 core-h).
# Submit from the repo root: sbatch jobs/jupiter/magi1/score_symmetry_run.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh

NAME=full_24000_plus6000_lr2e-6_d4aug_on_F3
CKPT="${MAGI1_SCRATCH}/magi1_dit_${NAME}/full_step006000.safetensors"
OUT="${MAGI1_OUTPUTS}/dit_experiments/${NAME}/sampling_sweep_4steps"
BEFORE="${MAGI1_OUTPUTS}/diagnostics/sampling_sweep/run10k_step10000"        # the +10,000 model, same sims and sampler
REFERENCE="${MAGI1_OUTPUTS}/diagnostics/run10k_checkpoints/r10k_step10000"   # names the 31 test sims
[[ -f "${CKPT}" ]] || { echo "no checkpoint ${CKPT}: the training has not finished" >&2; exit 1; }
mkdir -p "${OUT}"
NUM_GPUS=$(nvidia-smi -L | wc -l)
echo "job=${SLURM_JOB_ID} node=$(hostname) gpus=${NUM_GPUS} start=$(date -Is)"

for shard in $(seq 0 $((NUM_GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.eval.sampling_sweep --dit-ckpt "${CKPT}" --tag new --roundtrip \
        --split-sims 60 --test-sims-from "${REFERENCE}" --test-variants d4,sharp \
        --video-sims low_gamma=0000_gamma1.1299999952 mid_gamma=0250_gamma1.3999999762 high_gamma=0450_gamma1.7599999905 \
                     0456_gamma1.7599999905 \
        --model-label "MAGI-1 +6000 steps on the 8 symmetries" \
        --shard "${shard}" --num-shards "${NUM_GPUS}" --max-minutes 13 --out "${OUT}" \
        > "${MAGI1_LOGS}/score_symmetry_run_${SLURM_JOB_ID}_shard${shard}.log" 2>&1 &
done
wait
echo "scoring done=$(date -Is)"
python -m magi_finetuning.eval.sampling_sweep --report-only --out "${OUT}" --old-scores-from "${BEFORE}"
echo "end=$(date -Is)"
