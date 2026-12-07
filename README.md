# WinDiNet: Pretrained Video Models as Differentiable Physics Simulators

<p>
  <a href="https://arxiv.org/abs/2603.21210" target="_blank">
    <img src="https://img.shields.io/badge/arXiv-2603.21210-b31b1b.svg" alt="arXiv Paper"/>
  </a>
</p>

Wan 2.1 (VAE and DiT) as a surrogate for compressible-flow simulations: euler_mq (`datasets/eulermq`) and
2D-SRBA-OOOO (`datasets/srba_oooo`). The LTX-Video baseline it is compared against is Li's thesis,
`docs/references/weihao_li_master_thesis_2026.pdf`.

```bash
pip install -e .                 # the package is src/wanflow; without installing: PYTHONPATH=src
python scripts/train/train_vae.py configs/srba_oooo/vae.yaml --name <run> --desc "<what it tests>"
pytest tests
```

On LUMI the code runs in a container: `source jobs/lumi/lc/env.sh; "${RUN[@]}" python ...` (sets PYTHONPATH).

## Layout

```
src/wanflow/             the package
  data/                  specs, HDF5 reader, splits, FrameDataset, symmetries and crops, detail masks, DataConfig
  field_adapter/         fields to RGB images and back
  experiment/            config loading, provenance and weight files, run index, logs, lr schedule
  vae/ dit/ corrector/   one subpackage per stage: config, model, loss, evaluation; dit/compress: pruning, distillation
  distributed.py metrics.py benchmark.py video.py figures.py
scripts/train/           train_vae, train_dit, train_corrector
scripts/data/            field stats, latent encoding, rollout decoding, detail masks
scripts/eval/            sampling, results index
configs/                 YAML per stage; configs/<dataset>/ per dataset
jobs/lc, jobs/lumi/lc, jobs/jupiter/lc   run lists and Slurm launchers
results/                 run folders (config, metrics, figures, adapter weights)
docs/                    experiments.md (entry), vae/, dit/, srba_oooo.md, field_adapter/, video_spec.md, references/
tests/                   pytest
```

Wan-specific code lives only in `vae/`, `dit/`, `corrector/` and `REPO` (`src/wanflow/__init__.py`); the rest is
backbone-neutral.

Results and findings: `docs/experiments.md` (entry page), `docs/vae/`, `docs/dit/`, `docs/srba_oooo.md` and
`docs/field_adapter/`. Rules and cluster setup: `CLAUDE.md`.
