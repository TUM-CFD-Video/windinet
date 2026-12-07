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
pip install -e .
python scripts/train/train_vae.py configs/srba_oooo/vae.yaml --name <run> --desc "<what it tests>"
```

## Layout

```
src/wanflow/field_adapter/   fields to RGB images and back
src/wanflow/wan/             vae/, dit/, corrector/: one subpackage per stage; shared figures and weight files
src/wanflow/data/            dataset specs, splits, frame samplers
src/wanflow/experiment/      configs, provenance, run index, lr schedule, metrics
scripts/{train,data,eval}/ one script per stage, data step or evaluation
configs/                  YAML per stage, configs/<dataset>/ per dataset
jobs/lc, jobs/lumi/lc, jobs/jupiter/lc   run lists and Slurm launchers
results/                  run folders (config, metrics, figures, adapter weights)
docs/                     wan/, field_adapter/, video_spec.md, references/
tests/                    pytest
```

Results and findings: `docs/experiments.md` (entry page), `docs/vae/`, `docs/dit/`, `docs/srba_oooo.md` and `docs/field_adapter/`. Rules and cluster setup: `CLAUDE.md`.
