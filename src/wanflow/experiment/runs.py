"""Per-run records: what produced a run (provenance) and the index of a results stage.

A run folder holds config.yaml (the resolved config: name, description, every setting; re-runnable as is),
metrics.json (the outcome, plus the provenance block) and the figures and weights. Big files (vae, dit and cond
weights, example_*.pt; not the mp4s) go to `weights_dir` behind a symlink, so the repo keeps only the small adapter
weights. Weights are .safetensors; runs before 2026-12 hold .pt, which load_state reads too.
The index README.md of a stage folder is generated from those files; edit a description in config.yaml, not in the
index.
"""

from __future__ import annotations

import json
import platform
import shlex
import subprocess
import sys
import time
from pathlib import Path

import yaml

from wanflow.data.specs import EULERMQ, SPECS, Spec


def provenance(started: float, world: int = 1) -> dict:
    """Code version, command, library versions, GPUs and wall time of the run that is finishing now."""
    import diffusers  # imported here: the index script needs neither
    import torch

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip()
        except (subprocess.CalledProcessError, FileNotFoundError):
            return None

    return {
        "commit": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--", "src", "scripts", "configs")),
        "command": "python " + shlex.join(sys.argv),  # quoted, so it pastes back into a shell
        "python": platform.python_version(),
        "torch": str(torch.__version__),  # a str subclass that yaml cannot dump
        "diffusers": diffusers.__version__,
        "gpu": f"{world} x " + (torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu"),
        "started": time.strftime("%Y-%m-%d %H:%M", time.localtime(started)),
        "seconds": round(time.time() - started),
    }


def big_file(run_dir: Path, name: str, weights_dir: str | None = None) -> Path:
    """Where a large output of the run goes: <run_dir>/<name>, or with `weights_dir` the same path under weights_dir
    (the results tree mirrored, so nested stages of different runs cannot collide), symlinked from the run."""
    rel = run_dir.relative_to("results") if run_dir.parts[:1] == ("results",) else Path(run_dir.name)
    path = Path(weights_dir) / rel / name if weights_dir else run_dir / name
    if weights_dir:
        path.parent.mkdir(parents=True, exist_ok=True)
        (run_dir / name).unlink(missing_ok=True)
        (run_dir / name).symlink_to(path)
    return path


def save_state(run_dir: Path, name: str, state: dict, weights_dir: str | None = None) -> None:
    """`state` as <run_dir>/<name>: module weights as .safetensors, anything else (optimizer moments) as .pt."""
    import torch  # imported here: the index script needs no torch
    from safetensors.torch import save

    path = big_file(run_dir, name, weights_dir)
    tmp = path.with_suffix(".tmp" + path.suffix)  # replaced when complete: a kill mid-save keeps the previous file
    if path.suffix == ".safetensors":
        tmp.write_bytes(save({k: v.contiguous() for k, v in state.items()}))  # save_file ignores the umask: 0600
    else:
        torch.save(state, tmp)
    tmp.replace(path)


def weights_file(path: Path) -> Path:
    """The weights saved as `path` whatever its suffix: <stem>.safetensors, else <stem>.pt of runs before 2026-12;
    the .safetensors path if neither exists."""
    new, old = path.with_suffix(".safetensors"), path.with_suffix(".pt")
    return old if old.exists() and not new.exists() else new


def load_state(path: Path, device) -> dict:
    """The state dict saved as `path` (any suffix, see weights_file) on `device`."""
    import torch
    from safetensors.torch import load_file

    path = weights_file(path)
    if path.suffix == ".pt":
        return torch.load(path, map_location=device)
    return load_file(path, device=str(device))


def write_config(cfg: dict, path: Path) -> None:
    """The resolved config as YAML, with a header on how to re-run it."""
    head = f"# {cfg['name']}: {cfg.get('description', '')}\n# Re-run: python {sys.argv[0]} {path} --name <new name>\n"
    path.write_text(head + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True, width=200))


def run_dataset(run: str | Path) -> str:
    """The dataset of a run folder, from its config.yaml (runs before the field are eulermq)."""
    cfg = yaml.safe_load((Path(run) / "config.yaml").read_text())
    return cfg.get("data", {}).get("dataset", "eulermq")


def settings(cfg: dict) -> str:
    """One phrase per run: from what and how long it was trained; the stage's choices are in its config.yaml."""
    train, load = cfg.get("train", {}), cfg.get("load")
    parts = [f"from {Path(load).name}" + (f" @ {cfg['load_step']}" if cfg.get("load_step") else "")] if load else []
    if train.get("steps"):
        lr = train.get("lr", train.get("adapter_lr", 0))
        parts.append(f"{train['steps']} steps, lr {lr:g}, batch {train.get('batch_sims', 1)}")
    else:
        parts.append("eval only")
    return ", ".join(parts)


def run_row(run_dir: Path, label: str, spec: Spec = EULERMQ) -> list[str] | None:
    """One index row of a run (or of a stage nested in a run: `label` is its path from the stage dir)."""
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        return None
    metrics = json.loads(metrics_path.read_text())
    config_path = run_dir / "config.yaml"
    cfg = yaml.safe_load(config_path.read_text()) if config_path.exists() else metrics["config"]
    final = metrics["final"]
    vrmse = [final.get(f"vrmse_{f}") for f in spec.fields]  # None for a field the run's groups drop
    present = [v for v in vrmse if v is not None]
    prov = metrics.get("provenance", {})
    return [
        f"[{label}]({label}/)",
        cfg.get("description", "").replace("|", "\\|"),  # a bare | would end the table cell
        settings(cfg),
        *(f"{v:.3f}" if v is not None else "–" for v in vrmse),
        f"{final.get('vrmse_mean', sum(present) / len(present)):.3f}"
        + (f" ± {final['vrmse_std']:.3f}" if "vrmse_std" in final else ""),
        *(f"{final[k]:.3f}" if k in final else "–" for k in ("h1_mean", "ssim_mean")),
        (prov.get("commit") or "") + (" (dirty)" if prov.get("dirty") else ""),  # no git: commit is None
    ]


def run_rows(stage_dir: Path, folder: Path, spec: Spec = EULERMQ) -> list[list[str]]:
    """Index rows of `folder` and every folder below it, labelled by the path from the stage dir."""
    rows = [r] if (r := run_row(folder, str(folder.relative_to(stage_dir)), spec)) else []
    subs = sorted(p for p in folder.iterdir() if p.is_dir())
    return rows + [row for d in subs for row in run_rows(stage_dir, d, spec)]


def write_index(stage_dir: Path) -> Path:
    """README.md of a stage: one row per run folder at any depth, from config.yaml + metrics.json (families like
    `pairs/2dec`, continuations and evaluations like `run/stage` follow their parent). The dataset's columns come
    from the stage path (results/wan/<dataset>/...), eulermq when it names none."""
    spec = next((s for s in SPECS.values() if s.name in stage_dir.parts), EULERMQ)
    rows = [row for d in sorted(p for p in stage_dir.iterdir() if p.is_dir()) for row in run_rows(stage_dir, d, spec)]
    symbols = [spec.display.symbols[f] for f in spec.fields]
    head = ["run", "description", "settings", *symbols, "mean ± std over sims", "H1", "SSIM", "commit"]
    lines = [
        f"# Runs in `{stage_dir}`",
        "",
        "Generated by `scripts/eval/index_runs.py` from each run's config.yaml and metrics.json; do not edit.",
        "VRMSE per field on the test simulations in physical units (0.05 = 5 % of the field's spread), averaged over",
        "the simulations; ± is the std over simulations of the field mean. H1 = relative gradient error, SSIM as",
        "Wang et al. (rollouts; the other metrics are in metrics.json). Each folder holds config.yaml",
        "(re-runnable), metrics.json, panel.png, curves.png, adapter.safetensors and, for VAE fine-tunes,",
        "vae.safetensors (not in git; runs before 2026-12 hold .pt).",
        "A row `run/stage` is a continuation or evaluation of `run` (its own config.yaml names `load`).",
        "",
        "| " + " | ".join(head) + " |",
        "|" + "---|" * len(head),
    ]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    path = stage_dir / "README.md"
    path.write_text("\n".join(lines) + "\n")
    return path
