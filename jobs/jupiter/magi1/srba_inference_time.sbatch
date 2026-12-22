#!/bin/bash
#SBATCH --job-name=ig_srba_inftime
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:45:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Report 13: inference time of the 4.5B and the 118M SRBA one-step models, and LDE for the two 4.5B models.
# Usage: sbatch jobs/jupiter/magi1/srba_inference_time.sbatch   (estimate ~30 min, ~145 core-h; cap 216)
# 1. Timing (eval/time_inference.py), one model per GPU at once: 4.5B (report 12, pushforward) and 118M (report 13) at
#    4/16/32/64 sampler steps; the history-4 model (report 17) and the Δt model at strides 5 and 20 (report 18) at 4.
#    Outputs: $MAGI1_OUTPUTS/srba/inference_time/<name>.json
# 2. The 4.5B control and pushforward models re-scored with --detail-metrics (LDE), 4 shards each, no videos.
#    Outputs: $MAGI1_OUTPUTS/srba/onestep_eval_lde/r12_{control,pushforward}/summary.md
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET=srba PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8

C="${MAGI1_SCRATCH}/magi1_onestep_srba93"
T="${MAGI1_OUTPUTS}/srba/inference_time"
mkdir -p "${T}"
timing() {  # timing <gpu> <name> <time_inference options...>
    local gpu="$1" name="$2"
    shift 2
    CUDA_VISIBLE_DEVICES=${gpu} python -m magi_finetuning.eval.time_inference --label "${name}" --out "${T}/${name}.json" "$@" \
        > "${MAGI1_LOGS}/srba_inftime_${SLURM_JOB_ID}_${name}.log" 2>&1 \
        && echo "$(date -Is) timing ${name} ok" || echo "$(date -Is) timing ${name} FAILED"
}

echo "start=$(date -Is) node=$(hostname)"
timing 0 4.5B_pushforward --ckpt "${C}_s10_dirfix_pf/full_best.safetensors" --sampler-steps 4 16 32 64 --batch 1 8 &
timing 1 118M_10k --ckpt "${C}_s10_scratch_s12x768/full_best.safetensors" --sampler-steps 4 16 32 64 --batch 1 8 64 &
( timing 2 118M_history4 --ckpt "${C}_s10_h4_s12x768/full_best.safetensors" --sampler-steps 4 --batch 1 8
  timing 2 118M_dt_stride20 --ckpt "${C}_dt5_10_20_s12x768/full_best.safetensors" --stride 20 --sampler-steps 4 --batch 1 8 ) &
timing 3 118M_dt_stride5 --ckpt "${C}_dt5_10_20_s12x768/full_best.safetensors" --stride 5 --sampler-steps 4 --batch 1 8 &
wait

for run in "r12_control|${C}_s10_dirfix_ctrl" "r12_pushforward|${C}_s10_dirfix_pf"; do
    IFS='|' read -r name dir <<< "${run}"
    out="${MAGI1_OUTPUTS}/srba/onestep_eval_lde/${name}"
    mkdir -p "${out}"
    for shard in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.eval.onestep_eval --ckpt "${dir}/full_best.safetensors" \
            --out "${out}" --shard ${shard} --num-shards 4 --ensemble-d4 --detail-metrics --sampler-steps 4 \
            > "${MAGI1_LOGS}/srba_inftime_${SLURM_JOB_ID}_${name}_shard${shard}.log" 2>&1 &
    done
    wait
    python -m magi_finetuning.eval.onestep_eval --out "${out}" --report-only > /dev/null \
        && echo "$(date -Is) lde ${name} ok" || echo "$(date -Is) lde ${name} FAILED"
done
touch_scratch
echo "end=$(date -Is)"
