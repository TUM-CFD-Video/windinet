#!/bin/bash
# Download the Wan 2.1 VAE to the scratch HF cache.
# Run once on a login node (compute nodes are offline), from the repo root: bash jobs/lumi/lc/download_pretrained.sh
set -euo pipefail
source jobs/lumi/lc/env.sh
unset HF_HUB_OFFLINE
export HF_HOME="${HF_HUB_CACHE}/.hf_home"
mkdir -p "${HF_HUB_CACHE}"
"${RUN[@]}" hf download Wan-AI/Wan2.1-T2V-1.3B-Diffusers --include "vae/*"  # the VAE alone, ~500 MB
du -sh "${HF_HUB_CACHE}"
