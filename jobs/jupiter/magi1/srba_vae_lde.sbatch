#!/bin/bash
#SBATCH --job-name=ig_srba_vae_lde
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=03:00:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# LDE as a training objective for the SRBA VAE's decoder. The VAE round trip alone already scores LDE 0.216 on the
# test set (the best one-step DiT 0.246), so the decoder is retrained, the encoder frozen (train_vae --train decoder):
# the latent space stays exactly the same, and the 30k one-step DiT is scored with each new decoder, no retraining.
# Four lanes, one GPU each, from magi1_vae_srba_frames_d4 with its recipe, 600 steps (~9 s each on one GPU), LDE weight per lane:
#   GPU 0: 0 (control: the same fine-tuning without LDE)   GPU 1: 0.2   GPU 2: 0.4   GPU 3: 0.6
# Each lane then scores the 30k DiT on the test set with its decoder (8 orientations, detail metrics incl. LDE,
# videos). First a smoke stage (~5 min): 4 steps of an LDE run and a one-sim eval with it; the job stops if it fails.
# Logs: <logs>/srba_vae_lde_<job>_<run>.log.
# Usage: sbatch jobs/jupiter/magi1/srba_vae_lde.sbatch   (estimate ~2 h, ~580 core-h; cap 864)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET=srba
export PYTHONUNBUFFERED=1  # single-GPU lanes log to files: line by line

VAE="${MAGI1_SCRATCH}/magi1_vae_srba_frames_d4/vae_best.safetensors"
DIT="${MAGI1_SCRATCH}/magi1_onestep_srba93_s10_s12x768_cont30k/full_best.safetensors"
RECIPE=(--train decoder --init-from "${VAE}" --init zeros --decoder-extra-channels 16 --decoder-refine-channels 64
        --recon-loss vrmse_per_channel --io-lr-mult 20 --sds-weight 0 --clip 5 5 15 5 --frames-per-sim 8 --d4-shock)
VIDEOS=(mach1.3_1bubble=005_Mas1.30_sb1_Ax0.0129_Ay0.0081_Ar0.0035_BxNaN_ByNaN_BrNaN_CxNaN_CyNaN_CrNaN_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN
        mach1.7_3bubbles=143_Mas1.70_sb3_Ax0.0024_Ay0.0275_Ar0.0021_Bx0.0042_By0.0064_Br0.0021_Cx0.0106_Cy0.0222_Cr0.0021_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN
        mach2.1_5bubbles=281_Mas2.10_sb5_Ax0.0042_Ay0.0281_Ar0.0031_Bx0.0075_By0.0123_Br0.0031_Cx0.0110_Cy0.0230_Cr0.0031_Dx0.0113_Dy0.0315_Dr0.0031_Ex0.0138_Ey0.0079_Er0.0031)
PORT0=$(( 20000 + SLURM_JOB_ID % 10000 * 4 ))  # one rendezvous port per lane
for f in "${VAE}" "${DIT}"; do [[ -f "${f}" ]] || { echo "missing ${f}"; exit 1; }; done
echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is)"

train() {  # train <gpu> <run name> <train_vae options...>
    local gpu="$1" name="$2"
    shift 2
    echo "$(date -Is) train ${name} on GPU ${gpu}"
    CUDA_VISIBLE_DEVICES="${gpu}" python -m accelerate.commands.launch --num_machines 1 --num_processes 1 \
        --main_process_port $(( PORT0 + gpu )) --mixed_precision no -m magi_finetuning.train.train_vae "${RECIPE[@]}" \
        --ckpt-dir "${MAGI1_SCRATCH}/magi1_vae_srba_frames_d4_${name}" --out "${MAGI1_OUTPUTS}/srba/vae_frames_d4_${name}" \
        "$@" > "${MAGI1_LOGS}/srba_vae_lde_${SLURM_JOB_ID}_${name}.log" 2>&1 || { echo "$(date -Is) train ${name} FAILED"; return 1; }
}

evaluate() {  # evaluate <gpu> <run name> [onestep_eval options]: the 30k DiT on the test set with this run's decoder
    local gpu="$1" name="$2" out
    shift 2
    out="${MAGI1_OUTPUTS}/srba/onestep_eval/magi1_onestep_srba93_s10_s12x768_cont30k_full_best_steps4_vae_${name}"
    echo "$(date -Is) eval with ${name} on GPU ${gpu}"
    mkdir -p "${out}"
    CUDA_VISIBLE_DEVICES=${gpu} python -m magi_finetuning.eval.onestep_eval --ckpt "${DIT}" --out "${out}" \
        --vae-ckpt "${MAGI1_SCRATCH}/magi1_vae_srba_frames_d4_${name}/vae_best.safetensors" \
        --ensemble-d4 --detail-metrics --median-videos --sampler-steps 4 --video-sims "${VIDEOS[@]}" "$@" \
        > "${MAGI1_LOGS}/srba_vae_lde_${SLURM_JOB_ID}_eval_${name}.log" 2>&1 \
        && python -m magi_finetuning.eval.onestep_eval --out "${out}" --report-only > /dev/null \
        && echo "$(date -Is) eval with ${name} -> ${out} ok" || { echo "$(date -Is) eval with ${name} FAILED"; return 1; }
}

# smoke stage: 4 steps of an LDE run (2 val sims), then a one-sim eval of the 30k DiT with it
SMOKE="smoke${SLURM_JOB_ID}"
smoke_ok=1
train 0 ${SMOKE} --lde-weight 0.4 --steps 4 --warmup 1 --eval-every 2 --eval-samples 2 --log-every 1 --eval-at-start \
    --max-minutes 10 && evaluate 0 ${SMOKE} --only-sims "${VIDEOS[2]#*=}" || smoke_ok=0
rm -rf "${MAGI1_SCRATCH:?}"/magi1_vae_srba_frames_d4_${SMOKE} "${MAGI1_OUTPUTS:?}"/srba/vae_frames_d4_${SMOKE} \
    "${MAGI1_OUTPUTS:?}"/srba/onestep_eval/magi1_onestep_srba93_s10_s12x768_cont30k_full_best_steps4_vae_${SMOKE}
[[ ${smoke_ok} == 1 ]] || { echo "$(date -Is) smoke stage FAILED: see the ${SMOKE} logs; stopping"; exit 1; }
echo "$(date -Is) smoke stage ok"

gpu=0
for weight in 0 0.2 0.4 0.6; do
    name="dec_lde${weight/./}"
    (
        train ${gpu} ${name} --lde-weight ${weight} --steps 600 --warmup 100 --eval-every 100 --eval-samples 30 \
            --eval-frame-step 5 --eval-at-start --max-minutes 150 || true
        evaluate ${gpu} ${name} || true
    ) &
    gpu=$(( gpu + 1 ))
done
wait
touch_scratch
echo "end=$(date -Is)"
