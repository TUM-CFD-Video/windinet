#!/bin/bash
#SBATCH --job-name=ig_srba_lde_rescore
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:40:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Re-score the 118M SRBA models of reports 13 to 18 with --detail-metrics, which now includes Lars's LDE and front
# shift (magi_finetuning/eval/lars_metrics.py), each on the 60 test sims with the 8 orientations, sharded over the
# 4 GPUs; no videos. Outputs: $MAGI1_OUTPUTS/srba/onestep_eval_lde/<name>/summary.md.
# Usage: sbatch jobs/jupiter/magi1/srba_lde_rescore.sbatch   (about 25 min, ~120 core-h; cap 192)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET=srba
export PYTHONUNBUFFERED=1

C="${MAGI1_SCRATCH}/magi1_onestep_srba93"
RUNS=(  # name | checkpoint | extra onestep_eval options
    "r13_10k_steps4|${C}_s10_scratch_s12x768/full_best.safetensors|--sampler-steps 4"
    "r13_10k_steps32|${C}_s10_scratch_s12x768/full_best.safetensors|--sampler-steps 32"
    "r13_10k_steps64|${C}_s10_scratch_s12x768/full_best.safetensors|--sampler-steps 64"
    "r15_30k|${C}_s10_s12x768_cont30k/full_best.safetensors|--sampler-steps 4"
    "r15_15k_control|${C}_s10_s12x768_cont15k/full_best.safetensors|--sampler-steps 4"
    "r16_15k_pushforward|${C}_s10_s12x768_pf4/full_best.safetensors|--sampler-steps 4"
    "r17_history4|${C}_s10_h4_s12x768/full_best.safetensors|--sampler-steps 4"
    "r18_dt_stride10|${C}_dt5_10_20_s12x768/full_best.safetensors|--sampler-steps 4 --stride 10"
)
echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"
for run in "${RUNS[@]}"; do
    IFS='|' read -r name ckpt extra <<< "${run}"
    out="${MAGI1_OUTPUTS}/srba/onestep_eval_lde/${name}"
    mkdir -p "${out}"
    echo "$(date -Is) ${name}"
    for shard in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.eval.onestep_eval --ckpt "${ckpt}" --out "${out}" \
            --shard ${shard} --num-shards 4 --ensemble-d4 --detail-metrics ${extra} \
            > "${MAGI1_LOGS}/srba_lde_rescore_${SLURM_JOB_ID}_${name}_shard${shard}.log" 2>&1 &
    done
    wait
    python -m magi_finetuning.eval.onestep_eval --out "${out}" --report-only > /dev/null || echo "$(date -Is) ${name} FAILED"
done
touch_scratch
echo "end=$(date -Is)"
