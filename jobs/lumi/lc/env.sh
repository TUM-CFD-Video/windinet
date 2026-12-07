# Environment for windinet jobs on LUMI. Sourced by the launchers in this folder, from the repo root.
# Data, model weights (HF cache) and outputs live on project scratch under lc_work; the code runs in a ROCm container
# with the repo mounted at /workspace:  "${RUN[@]}" python <script> ...
SCRATCH=/scratch/project_465003416
WORK=${SCRATCH}/lc_work
CONTAINER=${CONTAINER:-/project/project_465003416/venvs/windinet_rocm.sif}  # built with cotainr from venv.yml
export WINDINET_WORK=${WORK}  # large outputs: latents, rollouts (scripts/data)
export HF_HUB_CACHE=${WORK}/hf_cache
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_PROGRESS_BARS=1 PYTHONUNBUFFERED=1 HDF5_USE_FILE_LOCKING=FALSE
export MIOPEN_USER_DB_PATH=/tmp/${USER}-miopen MIOPEN_CUSTOM_CACHE_DIR=/tmp/${USER}-miopen
export SRUN_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-1}  # srun no longer inherits --cpus-per-task
export PYTHONPATH=/workspace/src
RUN=(singularity exec -B "${PWD}":/workspace -B "${SCRATCH}" --pwd /workspace "${CONTAINER}")
