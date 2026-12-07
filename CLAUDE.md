# CLAUDE.md

Rules for working in this repository with Claude Code. It holds Lars's Wan 2.1 line (field adapter, VAE and DiT
stages) on branch `dev-lars/main`. This file is Lars's.

## Ownership and branches

- Everything here is Lars's. Weihao's LTX-Video pipeline (code, configs, jobs, outputs, docs) was removed; `main`
  and the history before the removal keep it.
- Layout of `src/wanflow`: `data` dataset access (specs, reader, splits, dataset, augment, detail, config);
  `field_adapter` the field-to-RGB map only; `experiment` run bookkeeping (config overrides, provenance, weight files,
  index, logs, lr schedule); `distributed`, `metrics`, `benchmark`, `video`, `figures` at the top; `vae`, `dit` (with
  `dit/compress`) and `corrector` one subpackage per stage (model wrapper, config schema, loss and evaluation).
- Wan-specific code only in `vae`, `dit`, `corrector` and `REPO` (`__init__.py`); everything else is backbone-neutral.
- Scripts in `scripts/train`, `scripts/data`, `scripts/eval`; one schema per script.
- Weihao's thesis (the LTX baseline we compare against) is `docs/references/weihao_li_master_thesis_2026.pdf`.
- One branch, `dev-lars/main`. It is never merged into `main`, and `main` is no longer merged into it.

## How to work

- Plan first: read, propose, and ask on every ambiguity with a recommendation and the reason. Do not start
  edits before the plan is agreed.
- Never commit on your own. Every change is reviewed by Lars first, and a commit happens only when he says
  so, for that change. Same for pushes and merges. Commit messages carry no co-author line.
- Never launch GPU jobs on your own. CPU smoke tests are fine.
- Report faithfully: what was verified, what was not.

## Code

- Python 3.11, `ruff` for lint and format (`pyproject.toml`, line length 120). Run `ruff check --fix` and
  `ruff format` on the files you touched.
- As little code as does the job, fast, and built to extend without rewriting: one implementation per concern,
  one config schema per script, one place per fact. Before adding a file, config or function, look for the one
  that already does it and extend it; a second copy of anything is a bug. Delete what a change makes unused.
- Be a professional SWE: keep good coding practices and well structured code but while keeping code simple and readable with clear non ai like naming no long ai like comments only comments where really necessary short and precise
- Small modules with one job each. Configs are pydantic models with `Field(description=...)`, CLIs use typer,
  paths use `pathlib`. Comments say why, not what; one-line docstrings.
- No new dependencies without asking. Tests: `pytest tests`.

## Experiments

- Every run needs `--name` (the results folder) and `--desc` (one sentence on what it tests). The script
  writes `config.yaml`, `metrics.json` with provenance, figures and `adapter.safetensors`; `vae.safetensors` is not
  in git (older runs: `.pt`).
- The `README.md` index of a results folder is generated (`scripts/eval/index_runs.py`); do not edit.
- A run folder stays only if a number in a document under `docs/` comes from it; every table there has a `run`
  column. Unused runs are deleted. New VAE-stage runs go to `results/wan/<dataset>/vae`; `results/field_adapter` is the
  finished adapter study.
- Settings live in the pydantic schema with defaults; a YAML names only what differs, a run variant is a `--set`.
- Documents are short: numbers in tables, one claim per sentence, no filler.

## Setup on a new machine

```bash
conda activate windinet                      # local: /home/schwollie/anaconda3/envs/windinet
pip install -e . && pip install ruff         # src layout: installs src/wanflow
# an env that still has the old editable `windinet`: pip uninstall -y windinet && pip install -e .
```

Older checkouts still in sparse-checkout cone mode: `git pull` first, only then `git sparse-checkout disable`; changing
the cone before the pull can delete git-ignored local files (datasets, checkpoints).

Configs reach the data through `datasets/<name>` (`datasets/eulermq`, `datasets/srba_oooo`): git-ignored symlinks to
scratch that hold no data.

Clusters: large outputs (latents, rollouts) go to `$WINDINET_WORK`, Hugging Face weights to `$HF_HUB_CACHE`.
The launchers (`jobs/lumi/lc`, `jobs/jupiter/lc`) source `env.sh` there, which sets both and PYTHONPATH to `src`,
and `run.sbatch <command>` runs any command on a full node (clusters bill node hours, so never request fewer GPUs).
Slurm logs go to `logs/lc/`. Local GPU is a 2080 Ti (11 GB, fp32 only).
