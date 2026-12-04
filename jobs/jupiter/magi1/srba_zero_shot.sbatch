#!/bin/bash
#SBATCH --job-name=ig_srba_zero_shot
#SBATCH --account=e-dev-2026d09-262
#SBATCH --partition=booster
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:25:00
#SBATCH --output=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.log
#SBATCH --error=/e/scratch/e-dev-2026d09-262/ig_work/logs/%x_%j.err

# The Euler-trained MAGI-1 (+6000 steps on the 8 orientations, VAE F3) on the 60 test sims of 2D_SRBA_OOOO without
# any SRBA training (magi_finetuning/eval/srba_zero_shot.py): SRBA in Euler's units, gamma 1.4, 4 steps, one
# rollout per sim from frames 0, 10 and 20, the VAE round trip and the "copy the given frame" baseline. Videos of
# one sim per Mach number from frames 0 and 20. Expected about 15 min (about 75 core-h); a run that is cut off
# continues on resubmission. Submit from the repo root: sbatch jobs/jupiter/magi1/srba_zero_shot.sbatch

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
source jobs/jupiter/magi1/magi1_env.sh

OUT="${MAGI1_OUTPUTS}/srba/zero_shot_d4aug_4steps"
mkdir -p "${OUT}"
NUM_GPUS=$(nvidia-smi -L | wc -l)
echo "job=${SLURM_JOB_ID} node=$(hostname) gpus=${NUM_GPUS} start=$(date -Is)"

for shard in $(seq 0 $((NUM_GPUS - 1))); do
    CUDA_VISIBLE_DEVICES=${shard} python -m magi_finetuning.eval.srba_zero_shot \
        --video-sims \
            mach1.3_1bubble=005_Mas1.30_sb1_Ax0.0129_Ay0.0081_Ar0.0035_BxNaN_ByNaN_BrNaN_CxNaN_CyNaN_CrNaN_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN \
            mach1.7_3bubbles=143_Mas1.70_sb3_Ax0.0024_Ay0.0275_Ar0.0021_Bx0.0042_By0.0064_Br0.0021_Cx0.0106_Cy0.0222_Cr0.0021_DxNaN_DyNaN_DrNaN_ExNaN_EyNaN_ErNaN \
            mach2.1_5bubbles=281_Mas2.10_sb5_Ax0.0042_Ay0.0281_Ar0.0031_Bx0.0075_By0.0123_Br0.0031_Cx0.0110_Cy0.0230_Cr0.0031_Dx0.0113_Dy0.0315_Dr0.0031_Ex0.0138_Ey0.0079_Er0.0031 \
        --shard "${shard}" --num-shards "${NUM_GPUS}" --max-minutes 21 --out "${OUT}" \
        > "${MAGI1_LOGS}/srba_zero_shot_${SLURM_JOB_ID}_shard${shard}.log" 2>&1 &
done
wait
echo "scoring done=$(date -Is)"
python -m magi_finetuning.eval.srba_zero_shot --report-only --out "${OUT}"
echo "end=$(date -Is)"
