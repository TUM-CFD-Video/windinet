"""Download one resolution of the euler_mq dataset from Hugging Face (rha6696/euler_mq) to JUPITER's project storage.

Lands at DATA_ROOT/<resolution>/ on the shared project dataset dir (not $SCRATCH_e_dev_2026d09_262, which is purged);
the checkout reaches it through the symlink datasets/eulermq -> DATA_ROOT. Needs internet: run it on a login node, not
in a job (compute nodes have none, and env.sh sets HF_HUB_OFFLINE=1).

From the repo root, windinet env active:
    python jobs/jupiter/lc/download_from_hf.py                 # 256x256_ds (default)
    python jobs/jupiter/lc/download_from_hf.py 128x128_ds
    python jobs/jupiter/lc/download_from_hf.py 512x512_orig
"""

import os

import typer
from huggingface_hub import snapshot_download

RESOLUTIONS = ["128x128_ds", "256x256_ds", "512x512_orig"]

DATA_ROOT = "/e/project1/e-dev-2026d09-262/datasets/euler_mq_dataset"


def main(
    resolution: str = typer.Argument(
        "256x256_ds",
        help=f"Which resolution folder to download. One of: {', '.join(RESOLUTIONS)}.",
    ),
) -> None:
    if resolution not in RESOLUTIONS:
        raise typer.BadParameter(f"resolution must be one of {RESOLUTIONS}, got {resolution!r}")

    os.makedirs(DATA_ROOT, exist_ok=True)

    snapshot_download(
        repo_id="rha6696/euler_mq",
        repo_type="dataset",
        allow_patterns=f"{resolution}/*",
        local_dir=DATA_ROOT,
    )


if __name__ == "__main__":
    typer.run(main)
