"""Configuration of the VAE stage: the field adapter and the Wan VAE behind it. One YAML, variants via CLI overrides."""

from __future__ import annotations

import json
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from windinet.data import frames
from windinet.data.specs import SPECS, Dataset, Spec


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class _Stage(_Base):
    """A stage's config: `results_dir` None becomes results/wan/<data.dataset>/<stage>."""

    stage: ClassVar[str]

    @model_validator(mode="after")
    def _results_dir(self):
        self.results_dir = self.results_dir or f"results/wan/{self.data.dataset}/{self.stage}"
        return self


class DataConfig(_Base):
    dataset: Dataset = Field(
        default="eulermq", description="which dataset (data.specs): fields, groups, splits, display"
    )
    h5_path: str = Field(description="training file; also the evaluation file unless test_h5 is set")
    test_h5: str | None = Field(
        default=None, description="separate test file; the training file is then split into train + val"
    )
    stats_json: str = Field(
        description="field means, stds and ranges (scripts/compute_channel_stats.py, scripts/wan/field_stats.py)"
    )
    val_sims: int = Field(
        default=500, description="with test_h5, eulermq: sims held out of the training file for validation"
    )
    split_seed: int = Field(default=42, description="with test_h5: seed of the train/val shuffle; 42 = LTX baseline")
    eval_sims: int = Field(default=100, description="validation sims evaluated mid-run (the first n)")
    test_sims: int | None = Field(default=None, description="test sims in the final eval (the first n); None = all")
    test_every: int = Field(
        default=5, description="without test_h5 (eulermq only): every n-th sim per gamma is held out"
    )
    test_gamma: float | None = Field(
        default=None,
        description="without test_h5 (eulermq only): hold out this whole gamma instead (extrapolation test)",
    )
    frames_per_sim: int = Field(
        default=2,
        description="frames read per simulation: random ones in a training step, fixed ones in validation (clip: "
        "consecutive, one clip, 4k + 1)",
    )
    clip: bool = Field(
        default=False, description="the frames are consecutive and pass the VAE as one clip, not as single frames"
    )
    eval_single_frames: bool = Field(
        default=False,
        description="VAE-stage evaluation (validation, test, latent statistics, videos) passes each frame through the "
        "VAE alone, without time compression, instead of the clip or whole trajectory as one clip; training unchanged",
    )
    frame_stride: int = Field(
        default=1,
        description="every n-th frame: in clips, and in whole trajectories (evaluation, latent encoding; 4k + 1 kept)",
    )
    stack_frames: bool = Field(
        default=False,
        description="the VAE also reads and writes the frame_stride - 1 frames before each kept frame, as channels of "
        "one image; time compression and latents stay those of the kept frames; starts as the unstacked VAE",
    )
    augment: bool = Field(
        default=False,
        description="training data under the dataset's symmetries (data.frames.symmetry): VAE-stage frames and clips "
        "under a random one, latent encoding stores every one, corrector: the Wan/truth pairs under one random one; "
        "evaluation never",
    )
    orientations: Literal["all", "flow"] = Field(
        default="all",
        description="with augment: all 8 D4 elements, or flow: only those that keep the dataset's flow direction "
        "(spec.direction; srba_oooo: identity and the flip of H)",
    )
    num_workers: int = Field(default=4, description="data-loader worker processes per training process")
    latents: str | None = Field(
        default=None,
        description="folder of DiT rollout latents (train_dit's rollouts): train and evaluate the decoders on decoding "
        "them against the same sims' whole trajectories (frame_stride), not on the round trip; the sims it holds",
    )

    @property
    def spec(self) -> Spec:
        return SPECS[self.dataset]

    @model_validator(mode="after")
    def _orientations(self):
        if self.orientations == "flow" and self.spec.direction is None:
            raise ValueError(f"data.orientations flow: dataset {self.dataset} has no flow direction")
        return self

    @property
    def symmetries(self) -> list[int]:
        """The D4 elements augment draws from (data.frames.symmetry); none without augment."""
        return frames.orientations(self.spec, self.orientations) if self.augment else []

    @property
    def clip_len(self) -> int:
        """Frames per VAE pass in training: the clip (stack_frames: every frame it spans), or 1 for single frames."""
        if self.stack_frames:
            return (self.frames_per_sim - 1) * self.frame_stride + 1
        return self.frames_per_sim if self.clip else 1

    def splits(self) -> dict[str, tuple[str, list[str]]]:
        """{'train' | 'val' | 'test': (h5 file, sim ids)}, see data.frames.splits."""
        return frames.splits(
            self.spec, self.h5_path, self.test_h5, self.val_sims, self.split_seed, self.test_every, self.test_gamma
        )


class AdapterConfig(_Base):
    groups: list[list[str]] | None = Field(
        default=None,
        description="field names per image (up to three: a colour image; more widen the VAE's in and out convolutions "
        "to that many channels); one VAE pass per group; other fields dropped; None = the dataset's groups",
    )
    log_fields: list[str] | None = Field(
        default=None,
        description="fields the adapter takes the log of before normalising; None = the dataset's (eulermq: density, "
        "pressure); the loss space keeps the dataset's either way",
    )
    clip_quantile: float = Field(
        default=0.98,
        gt=0,
        le=1,
        description="SoftClip init: this quantile of each channel's |value| lands at 0.9 of the range (1: the maximum)",
    )
    change_stats: str | None = Field(
        default=None,
        description="stats JSON of the change between the frames used (scripts/wan/field_stats.py --stride = "
        "data.frame_stride); set: each clip's first frame passes the adapter as a state, every later frame as its "
        "change from the one before through a second adapter on these stats, and the decoded changes are summed back "
        "to states; None = states",
    )


class LossConfig(_Base):
    rmse: float = Field(default=1.0, description="weight of the RMSE term, measured in z-scored field space")
    h1: float = Field(default=1.0, description="weight of the H1 seminorm term (spatial gradients), same space")
    latent: float = Field(
        default=0.0,
        description="weight of the latent anchor: per channel the squared batch mean and (std - 1)^2 of the normalised "
        "latents, toward the N(0, 1) of natural video that Wan's DiT was trained on; 0 = off",
    )
    kl: float = Field(
        default=0.0,
        description="weight of KL(q(z|x) || N(0, I)) on the encoder's raw posterior (before latents_mean/std), mean "
        "per latent element; > 0 also samples z in training (evaluation: posterior mean); 0 = off",
    )
    kind: Literal["rmse_h1", "l1_gdl", "amse"] = Field(
        default="rmse_h1",
        description="rmse_h1: the weighted RMSE + H1; l1_gdl: L1 + gradient-difference L1 (Mathieu et al. "
        "2016); amse: adjusted MSE per wavenumber shell (Subich et al. 2025), does not reward blur; same space",
    )
    between: float = Field(
        default=0.25,
        description="with data.stack_frames: weight of the RMSE on the in-between frames, added to the kept frames' "
        "terms",
    )


class TrainConfig(_Base):
    steps: int = Field(default=600, description="0 = evaluate only")
    batch_sims: int = Field(default=1, description="simulations per update (under torchrun: global, split over ranks)")
    micro_batch: int = Field(default=1, description="clips (frames without data.clip) per backward pass")
    adapter_lr: float = Field(default=3e-3, description="peak lr of the adapter; 0 = adapter fixed")
    vae_parts: Literal["none", "io", "decoder", "all"] = Field(
        default="none",
        description="which part of the Wan VAE to fine-tune alongside the adapter; io: its in and out convolutions",
    )
    precision: Literal["fp32", "mixed"] = Field(
        default="fp32", description="mixed: bf16 autocast in the VAE passes of training, fp32 weights; evaluation fp32"
    )
    checkpointing: bool = Field(
        default=True, description="recompute the VAE blocks in backward: less memory, about a third more time"
    )
    vae_per_group: bool = Field(
        default=False, description="one VAE (and so one fine-tuned decoder) per image group instead of one shared"
    )
    vae_lr: float = Field(default=5e-5, description="peak lr of the VAE parameters")
    io_lr: float | None = Field(
        default=None,
        description="peak lr of the VAE's in and out convolutions (the field interface) and, with latent_channels > "
        "16, of the widened latent layers, and of the new decoder blocks (decoder_attention, decoder_resblocks); "
        "None = vae_lr",
    )
    warmup_steps: int = Field(
        default=0,
        description="linear warm-up from 1 % of the peak, then cosine decay (the LTX recipe); 0 = constant lr",
    )
    lr_floor: float = Field(
        default=0.02, description="end of the cosine decay as a fraction of each peak lr (LTX: 1e-6 / 5e-5)"
    )
    max_grad_norm: float = Field(default=0.0, description="gradient clipping; 0 = off")
    eval_every: int = Field(
        default=300, description="validation every n updates; weights saved when its vrmse_mean improves (best kept)"
    )
    log_every: int = Field(default=10, description="training-progress line every n updates")
    seed: int = Field(default=0, description="torch and frame-sampling seed (+ rank under torchrun)")
    crops: dict[int, float] | None = Field(
        default=None,
        description="square crop size (multiple of 8, at most the frame size; the frame size = no crop) -> weight, "
        "normalised; one size per update, the same on every rank; per clip a random window on the 8 px grid, the same "
        "for its frames and fields; None = full frames; evaluation always full frames",
    )

    @model_validator(mode="after")
    def _crops(self):
        if bad := [s for s, w in (self.crops or {}).items() if s <= 0 or s % frames.ALIGN or w <= 0]:
            raise ValueError(f"train.crops: sizes {bad} are not positive multiples of {frames.ALIGN} with weight > 0")
        return self


class VaeStageConfig(_Stage):
    stage = "vae"
    name: str = Field(description="short run name: the results folder")
    description: str = Field(min_length=1, description="one sentence: what this run tests; shown in the results index")
    vae: Literal["none", "wan"] = Field(default="wan", description="'none' skips the VAE: adapter round trip only")
    latent_channels: int = Field(
        default=16,
        description="latent channels per VAE, a multiple of Wan's 16: the new ones start as copies of the pretrained "
        "ones that the decoder ignores (model.widen_latents), so the round trip starts as the pretrained one; the "
        "widened layers train at train.io_lr; > 16 needs train.vae_parts all",
    )
    channel_init: Literal["zero", "copy"] = Field(
        default="zero",
        description="VAE field channels beyond three (an adapter group of four fields): 'zero' starts them ignored and "
        "decoded as zero, 'copy' as the mean of the pretrained channels with the encoder inputs scaled by 3 / channels "
        "(model.widen_io)",
    )
    decoder_attention: list[Literal[0, 1, 2, 3]] = Field(
        default=[],
        description="decoder up blocks (0: 1/8 of the frame size, 1: 1/4, 2: 1/2, 3: full) that get a spatial "
        "attention block on their input, its output projection zeroed so the decoder starts unchanged "
        "(model.add_decoder_blocks)",
    )
    decoder_resblocks: list[Literal[0, 1, 2, 3]] = Field(
        default=[],
        description="decoder up blocks, indexed as decoder_attention, that get an extra residual block on their input, "
        "its last convolution zeroed",
    )
    data: DataConfig
    adapter: AdapterConfig = AdapterConfig()
    loss: LossConfig = LossConfig()
    train: TrainConfig = TrainConfig()
    load: str | None = Field(
        default=None,
        description="run folder to continue from: its adapter.pt and, if present, vae.pt or one vae_<group>.pt per VAE",
    )
    vae_load: str | None = Field(
        default=None,
        description="VAE-stage run folder (any dataset) whose vae.pt or vae_<group>.pt the VAEs take instead of those "
        "in `load`; the adapter still comes from `load`",
    )
    results_dir: str | None = Field(
        default=None, description="one folder per run is created here; None = results/wan/<data.dataset>/vae"
    )
    weights_dir: str | None = Field(
        default=None,
        description="where vae.pt (280+ MB) is written, with a symlink in the run folder; None = the run folder itself",
    )

    @model_validator(mode="after")
    def _groups(self):
        if self.adapter.groups is None:
            self.adapter.groups = [list(g) for g in self.data.spec.groups]
        named = {n for g in self.adapter.groups for n in g} | set(self.adapter.log_fields or [])
        if unknown := sorted(named - set(self.data.spec.fields)):
            raise ValueError(f"adapter fields {unknown} not in dataset {self.data.dataset}")
        if logs := [n for n in self.adapter.log_fields or [] if n.startswith("log_")]:
            raise ValueError(f"adapter.log_fields {logs} are already logs in dataset {self.data.dataset}")
        if self.loss.kl and self.train.vae_parts not in ("io", "all"):
            raise ValueError("loss.kl needs a trained encoder: train.vae_parts io or all")
        if self.train.crops and self.data.latents:
            raise ValueError("train.crops crops the round trip, not data.latents")
        if self.latent_channels < 16 or self.latent_channels % 16:
            raise ValueError(f"latent_channels {self.latent_channels} is not a positive multiple of 16")
        if self.latent_channels > 16 and (self.vae != "wan" or self.train.vae_parts != "all"):
            raise ValueError("latent_channels > 16 needs vae wan and train.vae_parts all: the new channels must train")
        for key in ("decoder_attention", "decoder_resblocks"):
            if len(set(blocks := getattr(self, key))) < len(blocks):
                raise ValueError(f"{key} {blocks} names a block twice")
            if blocks and (self.vae != "wan" or self.train.steps and self.train.vae_parts not in ("decoder", "all")):
                raise ValueError(f"{key} needs vae wan and train.vae_parts decoder or all")
        if self.data.eval_single_frames and self.data.latents:
            raise ValueError("data.eval_single_frames changes the round trip, data.latents only decodes")
        return self

    @model_validator(mode="after")
    def _changes(self):
        if self.adapter.change_stats is None:
            return self
        if not self.data.clip or self.data.eval_single_frames:
            raise ValueError("adapter.change_stats needs clips: data.clip and no data.eval_single_frames")
        stride = json.loads(Path(self.adapter.change_stats).read_text()).get("stride")
        if stride != self.data.frame_stride:
            raise ValueError(f"adapter.change_stats has stride {stride}, data.frame_stride is {self.data.frame_stride}")
        return self

    @model_validator(mode="after")
    def _stack(self):
        d = self.data
        conflicts = d.eval_single_frames or d.latents or self.adapter.change_stats
        if d.stack_frames and (self.vae != "wan" or not d.clip or conflicts):
            raise ValueError(
                "data.stack_frames needs vae wan and data.clip, and none of data.eval_single_frames, data.latents, "
                "adapter.change_stats"
            )
        return self
