#!/bin/bash
#SBATCH --job-name=ig_srba_panel4
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# Where does fine detail die? Truth / VAE round trip / one rollout / 8-way mean (eval/panel4.py) of the three video
# sims, for several one-step checkpoints at once (one GPU each, up to 4).
# Usage: sbatch [--export=ALL,PROBE_CKPT=<ckpt>,PROBE_GUIDE=<earlier ckpt>] jobs/jupiter/magi1/srba_panel4.sbatch <ckpt> [...]
# (up to 3 ckpts with the probe)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh
export MAGI_DATASET="${MAGI_DATASET:-srba}"  # srba: the 93-frame data; srba101: the old 101 frames
M13=005_Mas1.30_sb1_Ax0.0129_Ay0.0081_Ar0.0035_BxNaN_ByNaN_BrNaN_CxNaN_CyNaN_CrNaN_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN
M17=143_Mas1.70_sb3_Ax0.0024_Ay0.0275_Ar0.0021_Bx0.0042_By0.0064_Br0.0021_Cx0.0106_Cy0.0222_Cr0.0021_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN
M21=281_Mas2.10_sb5_Ax0.0042_Ay0.0281_Ar0.0031_Bx0.0075_By0.0123_Br0.0031_Cx0.0110_Cy0.0230_Cr0.0031_Dx0.0113_Dy0.0315_Dr0.0031_Ex0.0138_Ey0.0079_Er0.0031
gpu=0
for CKPT in "$@"; do
    OUT="${MAGI1_OUTPUTS}/srba/panel4/$(basename "$(dirname "${CKPT}")")"
    mkdir -p "${OUT}"
    CUDA_VISIBLE_DEVICES=${gpu} python -m magi_finetuning.eval.onestep_eval --ckpt "${CKPT}" --out "${OUT}" \
        --ensemble-d4 --only-sims ${M21} ${M17} ${M13} \
        --panel-sims mach2.1_5bubbles=${M21} mach1.7_3bubbles=${M17} mach1.3_1bubble=${M13} \
        > "${MAGI1_LOGS}/srba_panel4_${SLURM_JOB_ID}_gpu${gpu}.log" 2>&1 &
    gpu=$((gpu + 1))
done
if [ -n "${PROBE_CKPT:-}" ]; then  # sbatch --export=ALL,PROBE_CKPT=...,PROBE_GUIDE=...: eval/detail_probe.py on the next GPU
    CUDA_VISIBLE_DEVICES=${gpu} python -m magi_finetuning.eval.detail_probe --ckpt "${PROBE_CKPT}" \
        ${PROBE_GUIDE:+--guide-ckpt "${PROBE_GUIDE}"} --sim ${M21} --frame 90 \
        --out "${MAGI1_OUTPUTS}/srba/panel4/probe_$(basename "$(dirname "${PROBE_CKPT}")")" \
        > "${MAGI1_LOGS}/srba_panel4_${SLURM_JOB_ID}_probe.log" 2>&1 &
fi
wait
for CKPT in "$@"; do
    python -m magi_finetuning.eval.onestep_eval --out "${MAGI1_OUTPUTS}/srba/panel4/$(basename "$(dirname "${CKPT}")")" --report-only
done
echo "outputs: ${MAGI1_OUTPUTS}/srba/panel4"
