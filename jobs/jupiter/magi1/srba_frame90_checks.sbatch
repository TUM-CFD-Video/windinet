#!/bin/bash
#SBATCH --job-name=ig_srba_frame90
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:20:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Three quick checks of finished SRBA models, evals only, one process per GPU.
# Usage: sbatch jobs/jupiter/magi1/srba_frame90_checks.sbatch   (estimate ~10 min, ~50 core-h; cap 96)
# 1. Frame 90 of 281_Mas2.10_sb5 from the 30k [1, 1, 10] model at 4 and 32 sampler steps (dumps for
#    eval/sampler_steps.py, like the 10k model's in sampler_steps/).
# 2. Δt model at stride 20 (4 hops) against the 10k model (8 hops of 10) on the same true frames 20, 40, 60, 80 of all
#    60 test sims (onestep_eval --subset-frames); the Δt model at stride 10 and the 30k model too.
# 3. The same sim from the 30k model with the LDE-loss decoders (weights 0, 0.2, 0.6; srba_vae_lde.sbatch): dumps.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET=srba PYTHONUNBUFFERED=1

C="${MAGI1_SCRATCH}/magi1_onestep_srba93"
A="${C}_s10_s12x768_cont30k/full_best.safetensors"
B="${C}_s10_scratch_s12x768/full_best.safetensors"
D="${C}_dt5_10_20_s12x768/full_best.safetensors"
SIM=281_Mas2.10_sb5_Ax0.0042_Ay0.0281_Ar0.0031_Bx0.0075_By0.0123_Br0.0031_Cx0.0110_Cy0.0230_Cr0.0031_Dx0.0113_Dy0.0315_Dr0.0031_Ex0.0138_Ey0.0079_Er0.0031
O="${MAGI1_OUTPUTS}/srba"
SUBSET=(--subset-frames 20 40 60 80)

run() {  # run <gpu> <out dir> <onestep_eval options...>
    local gpu="$1" out="$2"
    shift 2
    mkdir -p "${out}"
    CUDA_VISIBLE_DEVICES=${gpu} python -m magi_finetuning.eval.onestep_eval --out "${out}" --ensemble-d4 "$@" \
        > "${MAGI1_LOGS}/srba_frame90_${SLURM_JOB_ID}_$(basename "$(dirname "${out}")")_$(basename "${out}").log" 2>&1 \
        && python -m magi_finetuning.eval.onestep_eval --out "${out}" --report-only > /dev/null \
        && echo "$(date -Is) ${out} ok" || echo "$(date -Is) ${out} FAILED"
}

echo "start=$(date -Is) node=$(hostname)"
DUMP=(--only-sims "${SIM}" --dump-sims "mach2_1_5bubbles=${SIM}" --detail-metrics)
( run 0 "${O}/sampler_steps/magi1_onestep_srba93_s10_s12x768_cont30k/steps4" --ckpt "${A}" --sampler-steps 4 "${DUMP[@]}"
  run 0 "${O}/onestep_eval_subset/r15_30k" --ckpt "${A}" "${SUBSET[@]}" ) &
( run 1 "${O}/sampler_steps/magi1_onestep_srba93_s10_s12x768_cont30k/steps32" --ckpt "${A}" --sampler-steps 32 "${DUMP[@]}"
  run 1 "${O}/onestep_eval_subset/r18_dt_stride10" --ckpt "${D}" --stride 10 "${SUBSET[@]}" ) &
lde() { run "$1" "${O}/vae_lde_zoom/$2" --ckpt "${A}" --vae-ckpt "${MAGI1_SCRATCH}/magi1_vae_srba_frames_d4_$2/vae_best.safetensors" "${DUMP[@]}"; }
( run 2 "${O}/onestep_eval_subset/r13_10k" --ckpt "${B}" "${SUBSET[@]}"
  lde 2 dec_lde0 ) &
( run 3 "${O}/onestep_eval_subset/r18_dt_stride20" --ckpt "${D}" --stride 20 "${SUBSET[@]}"
  lde 3 dec_lde02
  lde 3 dec_lde06 ) &
wait
echo "end=$(date -Is)"
