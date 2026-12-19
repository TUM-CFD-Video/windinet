#!/bin/bash
#SBATCH --job-name=ig_srba_packed
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=06:30:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Four small-DiT (s12x768, 118M) experiments packed on one node (billing is per node): three lanes run side by side,
# each on its own GPUs, each run followed by its test-set eval (8 orientations, detail metrics) on the same GPUs.
#   GPU 0     A  the 10k-step [1, 1, 10] model, +20k steps (lr 1e-4, cosine)              -> s10_s12x768_cont30k
#   GPU 1, 2  B  history [4, 1, 10] from scratch, 10k steps                                -> s10_h4_s12x768
#             D  Δt conditioning: strides 5, 10, 20 in one model, from scratch, 10k steps  -> dt5_10_20_s12x768
#                (scored at strides 5, 10 and 20)
#   GPU 3     C  pushforward depth 1..4 (half the pairs), from the 10k model, +5k steps    -> s10_s12x768_pf4
#             C0 the same +5k steps without pushforward (control for C)                     -> s10_s12x768_cont15k
# First a smoke stage (~5 min): 20-step runs of history, Δt and pushforward and one-sim evals of them; the job stops
# if one fails. --max-minutes keeps every lane inside the time limit. Logs: <logs>/srba_packed_<job>_<run>.log.
# Usage: sbatch jobs/jupiter/magi1/srba_packed_lanes.sbatch   (4 h 49 min, ~1,390 core-h on 2026-12-18; cap 1,872)
#   sbatch --export=ALL,SAMPLER_STEPS=32 ...: sampler steps of the validation and eval rollouts (default 4)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET=srba
export PYTHONUNBUFFERED=1  # single-GPU lanes log to files: line by line, not in 8 KB blocks

STEPS="${SAMPLER_STEPS:-4}"
VAE="${MAGI1_SCRATCH}/magi1_vae_srba_frames_d4/vae_best.safetensors"
BASE10K="${MAGI1_SCRATCH}/magi1_onestep_srba93_s10_scratch_s12x768/full_step010000.safetensors"
COMMON=(--d4-shock --start0-frac 0.3 --arch s12x768 --ema 0.999 --lr-min 1e-6 --eval-every 500 --save-every 2500
        --tf32 --compile --latent-cache "${MAGI1_SCRATCH}/magi1_latents_srba93_d4shock_vaed4" --vae-ckpt "${VAE}"
        --val-sampler-steps "${STEPS}")
VIDEOS=(mach1.3_1bubble=005_Mas1.30_sb1_Ax0.0129_Ay0.0081_Ar0.0035_BxNaN_ByNaN_BrNaN_CxNaN_CyNaN_CrNaN_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN
        mach1.7_3bubbles=143_Mas1.70_sb3_Ax0.0024_Ay0.0275_Ar0.0021_Bx0.0042_By0.0064_Br0.0021_Cx0.0106_Cy0.0222_Cr0.0021_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN
        mach2.1_5bubbles=281_Mas2.10_sb5_Ax0.0042_Ay0.0281_Ar0.0031_Bx0.0075_By0.0123_Br0.0031_Cx0.0110_Cy0.0230_Cr0.0031_Dx0.0113_Dy0.0315_Dr0.0031_Ex0.0138_Ey0.0079_Er0.0031)
PORT0=$(( 20000 + SLURM_JOB_ID % 10000 * 4 ))  # one rendezvous port per lane
[[ -f "${BASE10K}" ]] || { echo "missing ${BASE10K}"; exit 1; }
echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is) sampler_steps=${STEPS}"

train() {  # train <gpus, e.g. 1,2> <lane> <run name> <train_onestep options...>
    local gpus="$1" lane="$2" name="$3" n multi=""
    shift 3
    n=$(( $(tr -cd , <<< "${gpus}" | wc -c) + 1 ))
    [[ ${n} -gt 1 ]] && multi="--multi_gpu"
    echo "$(date -Is) train ${name} on GPU ${gpus}"
    CUDA_VISIBLE_DEVICES="${gpus}" python -m accelerate.commands.launch ${multi} --num_machines 1 --num_processes ${n} \
        --main_process_port $(( PORT0 + lane )) --mixed_precision no -m magi_finetuning.train.train_onestep \
        "${COMMON[@]}" --out "${MAGI1_OUTPUTS}/srba/onestep_${SLURM_JOB_ID}_${name}" \
        --ckpt-dir "${MAGI1_SCRATCH}/magi1_onestep_srba93_${name}" "$@" \
        > "${MAGI1_LOGS}/srba_packed_${SLURM_JOB_ID}_${name}.log" 2>&1 || { echo "$(date -Is) train ${name} FAILED"; return 1; }
}

evaluate() {  # evaluate <gpus> <run name> [stride] [onestep_eval options]: test set, sharded over the lane's GPUs
    local gpus="$1" name="$2" stride="${3:-}" ckpt out shard k=0 failed=0 pids=()
    shift 2; [[ $# -gt 0 ]] && shift
    ckpt="${MAGI1_SCRATCH}/magi1_onestep_srba93_${name}/full_best.safetensors"
    out="${MAGI1_OUTPUTS}/srba/onestep_eval/magi1_onestep_srba93_${name}_full_best_steps${STEPS}${stride:+_stride${stride}}"
    [[ -f "${ckpt}" ]] || { echo "$(date -Is) eval ${name}: no ${ckpt}"; return 0; }
    echo "$(date -Is) eval ${name}${stride:+ at stride ${stride}} on GPU ${gpus}"
    mkdir -p "${out}"
    IFS=, read -ra devices <<< "${gpus}"
    for shard in "${devices[@]}"; do
        CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.eval.onestep_eval --ckpt "${ckpt}" --out "${out}" \
            --shard ${k} --num-shards ${#devices[@]} --ensemble-d4 --detail-metrics --median-videos \
            --sampler-steps "${STEPS}" ${stride:+--stride ${stride}} --video-sims "${VIDEOS[@]}" "$@" \
            > "${MAGI1_LOGS}/srba_packed_${SLURM_JOB_ID}_eval_${name}${stride:+_stride${stride}}_shard${k}.log" 2>&1 &
        pids+=($!)
        k=$(( k + 1 ))
    done
    for pid in "${pids[@]}"; do wait "${pid}" || failed=1; done
    python -m magi_finetuning.eval.onestep_eval --out "${out}" --report-only > /dev/null || failed=1
    echo "$(date -Is) eval ${name}${stride:+ at stride ${stride}} -> ${out} $([[ ${failed} == 0 ]] && echo ok || echo FAILED)"
    return ${failed}
}

# smoke stage: the new code paths for 20 steps each (GPUs 0, 1, 2 at once), then a one-sim eval of each
SMOKE="smoke${SLURM_JOB_ID}"
SHORT=(--steps 20 --warmup 5 --eval-every 10 --save-every 20 --max-minutes 10)
pids=()
train 0 0 ${SMOKE}_h4 --stride 10 --history 4 --sims-per-micro 4 "${SHORT[@]}" & pids+=($!)
train 1 1 ${SMOKE}_dt --stride 10 --strides 5 10 20 --sims-per-micro 8 "${SHORT[@]}" & pids+=($!)
train 2 2 ${SMOKE}_pf --stride 10 --init-from "${BASE10K}" --sims-per-micro 8 --pushforward-frac 0.5 \
    --pushforward-depth 4 "${SHORT[@]}" & pids+=($!)
smoke_ok=1
for pid in "${pids[@]}"; do wait "${pid}" || smoke_ok=0; done
ONE=(--only-sims "${VIDEOS[2]#*=}")
if [[ ${smoke_ok} == 1 ]]; then
    pids=()
    evaluate 0 ${SMOKE}_h4 "" "${ONE[@]}" & pids+=($!)
    evaluate 1 ${SMOKE}_dt 20 "${ONE[@]}" & pids+=($!)
    evaluate 2 ${SMOKE}_pf "" "${ONE[@]}" & pids+=($!)
    for pid in "${pids[@]}"; do wait "${pid}" || smoke_ok=0; done
fi
rm -rf "${MAGI1_SCRATCH:?}"/magi1_onestep_srba93_${SMOKE}_* "${MAGI1_OUTPUTS:?}"/srba/onestep_${SLURM_JOB_ID}_${SMOKE}_* \
    "${MAGI1_OUTPUTS:?}"/srba/onestep_eval/magi1_onestep_srba93_${SMOKE}_*
[[ ${smoke_ok} == 1 ]] || { echo "$(date -Is) smoke stage FAILED: see the ${SMOKE} logs; stopping"; exit 1; }
echo "$(date -Is) smoke stage ok"

(   # lane A
    train 0 0 s10_s12x768_cont30k --stride 10 --init-from "${BASE10K}" --lr 1e-4 --warmup 200 --steps 20000 \
        --sims-per-micro 8 --max-minutes 325 || true
    evaluate 0 s10_s12x768_cont30k || true
) &
(   # lane B, then D
    train 1,2 1 s10_h4_s12x768 --stride 10 --history 4 --lr 2e-4 --warmup 500 --steps 10000 --sims-per-micro 4 \
        --max-minutes 230 || true
    evaluate 1,2 s10_h4_s12x768 || true
    train 1,2 1 dt5_10_20_s12x768 --stride 10 --strides 5 10 20 --lr 2e-4 --warmup 500 --steps 10000 \
        --sims-per-micro 8 --max-minutes 90 || true
    for stride in 10 5 20; do evaluate 1,2 dt5_10_20_s12x768 ${stride} || true; done
) &
(   # lane C, then C0
    train 3 2 s10_s12x768_pf4 --stride 10 --init-from "${BASE10K}" --lr 1e-4 --warmup 200 --steps 5000 \
        --sims-per-micro 8 --pushforward-frac 0.5 --pushforward-depth 4 --pushforward-sampler-steps 4 --max-minutes 215 || true
    evaluate 3 s10_s12x768_pf4 || true
    train 3 2 s10_s12x768_cont15k --stride 10 --init-from "${BASE10K}" --lr 1e-4 --warmup 200 --steps 5000 \
        --sims-per-micro 8 --max-minutes 80 || true
    evaluate 3 s10_s12x768_cont15k || true
) &
wait
touch_scratch
echo "end=$(date -Is)"
