#!/bin/bash
#SBATCH --job-name=ig_sharp_symmetry
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:15:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Sharper predictions from the 8 symmetry rollouts (magi_finetuning/eval/sampling_sweep.py, --test-variants d4,sharp)
# on the 31 test sims of the 4-step scoring, no further model calls: per-pixel median, per-pixel closest sample, the
# closest whole sample, and the frequency split (large scales of the mean + fine detail of the closest sample).
# Panels and videos of the median and the masked splits for the low / mid / high gamma cases and sim 0456, whose 8
# rollouts are also saved. Expected about 8 min (about 38 core-h); a run that is cut off continues on resubmission.
# (--test-variants d4,sharp,refine adds the mean noised back and denoised by the model: about 6 min more.)
# Submit from the repo root: sbatch jobs/jupiter/magi1/sharp_symmetry_31.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh

OUT="${MAGI1_OUTPUTS}/diagnostics/sampling_sweep/run10k_step10000_sharp"
NEW="${MAGI1_SCRATCH}/magi1_dit_full_14000_plus10000_lr5e-6_fast_on_F3/full_step010000.safetensors"
REFERENCE="${MAGI1_OUTPUTS}/diagnostics/run10k_checkpoints/r10k_step10000"   # the 31 test sims, same sampler
mkdir -p "${OUT}"
NUM_GPUS=$(nvidia-smi -L | wc -l)
echo "job=${SLURM_JOB_ID} node=$(hostname) gpus=${NUM_GPUS} start=$(date -Is)"

for shard in $(seq 0 $((NUM_GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.eval.sampling_sweep --dit-ckpt "${NEW}" --tag new --roundtrip \
        --test-sims-from "${REFERENCE}" --test-variants d4,sharp \
        --video-sims low_gamma=0000_gamma1.1299999952 mid_gamma=0250_gamma1.3999999762 high_gamma=0450_gamma1.7599999905 \
                     0456_gamma1.7599999905 \
        --shard "${shard}" --num-shards "${NUM_GPUS}" --max-minutes 12 --out "${OUT}" \
        > "${MAGI1_LOGS}/sharp_symmetry_${SLURM_JOB_ID}_shard${shard}.log" 2>&1 &
done
wait
echo "scoring done=$(date -Is)"
python -m magi_finetuning.eval.sampling_sweep --report-only --out "${OUT}" --test-sims-from "${REFERENCE}"
echo "end=$(date -Is)"
