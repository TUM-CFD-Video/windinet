#!/bin/bash
#SBATCH --job-name=ig_srba_onestep
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:25:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# One-step MAGI-1 [1, 1, s] on 2D_SRBA_OOOO (magi_finetuning/train/train_onestep.py): released MAGI-1 weights, full
# finetune (Euler recipe), single-frame SRBA VAE, conditioned on Mach number and bubble count (+ --time-scalar).
# Pass the run's options after the script, e.g. the smoke test:
#   sbatch jobs/jupiter/magi1/srba_onestep.sbatch --stride 10 --steps 30 --eval-every 15 --save-every 1000 \
#       --ckpt-dir /e/scratch/e-dev-2026d09-262/ig_work/magi1_onestep_srba_s10_smoke
# A full run sets its own --time with sbatch --time=HH:MM:SS and --max-minutes; --resume continues a stopped run.

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET="${MAGI_DATASET:-srba}"  # srba: the 93-frame data; srba101: the old 101 frames

VAE="${VAE_CKPT:-${MAGI1_SCRATCH}/magi1_vae_srba_frames/vae_best.safetensors}"  # sbatch --export=ALL,VAE_CKPT=... for another
echo "job=${SLURM_JOB_ID} node=$(hostname) start=$(date -Is) args=$*"
if [[ -n "${PRECHECK:-}" ]]; then  # sbatch --export=ALL,PRECHECK=<module [args]>: a test on GPU 0 first; stops the job if it fails
    python -m ${PRECHECK}
fi
launch_4gpu -m magi_finetuning.train.train_onestep --vae-ckpt "${VAE}" \
    --out "${MAGI1_OUTPUTS}/srba/onestep_${SLURM_JOB_ID}" "$@"
if [[ -n "${EVAL_CKPT:-}" ]]; then  # sbatch --export=ALL,EVAL_CKPT=<ckpt-dir>/full_best.safetensors: test-set eval in this job
    bash jobs/jupiter/magi1/srba_onestep_eval.sbatch "${EVAL_CKPT}" --ensemble-d4  # (~10 min, no second queue wait)
fi
touch_scratch
echo "end=$(date -Is)"
