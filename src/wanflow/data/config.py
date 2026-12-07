"""The data section of every stage config: dataset, files, splits, frame sampling, augmentation."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from wanflow.data import augment, splits
from wanflow.data.specs import SPECS, Dataset, Spec


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(_Base):
    dataset: Dataset = Field(
        default="eulermq", description="which dataset (data.specs): fields, groups, splits, display"
    )
    h5_path: str = Field(description="training file; also the evaluation file unless test_h5 is set")
    test_h5: str | None = Field(
        default=None, description="separate test file; the training file is then split into train + val"
    )
    stats_json: str = Field(description="field means, stds and ranges (scripts/data/field_stats.py)")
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
        description="training data under the dataset's symmetries (data.augment.symmetry): VAE-stage frames and clips "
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
        """The D4 elements augment draws from (data.augment.symmetry); none without augment."""
        return augment.orientations(self.spec, self.orientations) if self.augment else []

    @property
    def clip_len(self) -> int:
        """Frames per VAE pass in training: the clip (stack_frames: every frame it spans), or 1 for single frames."""
        if self.stack_frames:
            return (self.frames_per_sim - 1) * self.frame_stride + 1
        return self.frames_per_sim if self.clip else 1

    def splits(self) -> dict[str, tuple[str, list[str]]]:
        """{'train' | 'val' | 'test': (h5 file, sim ids)}, see data.splits.splits."""
        return splits.splits(
            self.spec, self.h5_path, self.test_h5, self.val_sims, self.split_seed, self.test_every, self.test_gamma
        )
