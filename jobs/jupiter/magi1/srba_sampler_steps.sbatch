#!/bin/bash
#SBATCH --job-name=ig_srba_sampler_steps
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:45:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Sampler-step check of a one-step SRBA checkpoint (eval/onestep_eval.py + eval/sampler_steps.py): the test set rolled
# out with 4, 16, 32 and 64 Euler steps per rollout step, each with the 8 orientations (--ensemble-d4) and the detail
# metrics (fine-scale power, CRPS); then the comparison table, frame-90 zoom panels and side-by-side videos of 281.
# Usage: sbatch jobs/jupiter/magi1/srba_sampler_steps.sbatch <checkpoint .safetensors> [step counts, default 4 16 32 64]
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET="${MAGI_DATASET:-srba}"
CKPT="$1"; shift
if [[ $# -gt 0 ]]; then STEPS=("$@"); else STEPS=(4 16 32 64); fi
SIM=mach2.1_5bubbles=281_Mas2.10_sb5_Ax0.0042_Ay0.0281_Ar0.0031_Bx0.0075_By0.0123_Br0.0031_Cx0.0110_Cy0.0230_Cr0.0031_Dx0.0113_Dy0.0315_Dr0.0031_Ex0.0138_Ey0.0079_Er0.0031
BASE="${MAGI1_OUTPUTS}/srba/sampler_steps/$(basename "$(dirname "${CKPT}")")"
echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is) ckpt=${CKPT} steps=${STEPS[*]}"
runs=()
for n in "${STEPS[@]}"; do
    OUT="${BASE}/steps${n}"
    mkdir -p "${OUT}"
    for shard in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.eval.onestep_eval --ckpt "${CKPT}" --out "${OUT}" \
            --shard ${shard} --num-shards 4 --ensemble-d4 --detail-metrics --median-videos --sampler-steps "${n}" \
            --video-sims "${SIM}" --dump-sims "${SIM}" \
            > "${MAGI1_LOGS}/srba_sampler_steps_${SLURM_JOB_ID}_steps${n}_shard${shard}.log" 2>&1 &
    done
    wait
    python -m magi_finetuning.eval.onestep_eval --out "${OUT}" --report-only > /dev/null
    echo "steps ${n} done $(date -Is)"
    runs+=("${n}=${OUT}")
done
python -m magi_finetuning.eval.sampler_steps --runs "${runs[@]}" --sim mach2_1_5bubbles --show 4 32 64 --out "${BASE}"
echo "outputs: ${BASE}"
echo "end=$(date -Is)"
