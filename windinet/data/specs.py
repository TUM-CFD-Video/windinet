"""The datasets the pipeline runs on: every fact the code needs about each, in one place."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from windinet.training.shockwave_data import parse_gamma


@dataclass(frozen=True)
class Display:
    """How videos, logs and the results index show a dataset."""

    symbols: dict[str, str]  # per field
    frame_dt: float  # time between stored frames, in time_unit
    time_unit: str
    slowdown: float  # video seconds per time_unit
    origin: str  # imshow's; 'lower' draws row 0 at the bottom
    condition: Callable[[dict[str, float]], str]  # scalars -> title text
    widths: dict[str, float] | None  # asinh width in σ per shown field (absent: linear); None: video.py defaults


@dataclass(frozen=True)
class Physics:
    """What the PDE-balance metrics need of a dataset."""

    dx: float  # grid spacing in display.time_unit times m/s (µm for µs), so dt/dx needs no conversion
    density: str  # a log_ field
    pressure: str


@dataclass(frozen=True)
class Spec:
    """One dataset. A field log_<f> is read as ln of the stored f."""

    name: str
    fields: tuple[str, ...]  # FrameSampler's channel order
    vector: tuple[str, str] | None  # vector components along H (rows) and W (columns)
    direction: tuple[float, float] | None  # (H, W) unit vector of the flow, a DiT condition turned by `symmetry`
    groups: tuple[tuple[str, ...], ...]  # default adapter images
    log_fields: frozenset[str]  # default adapter log fields; also the loss space (base_norm)
    shared_vector_scale: bool  # both vector components on one mean-free scale, so the 8 orientations share statistics
    scalars: Callable[[str], dict[str, float]]  # sim id -> condition; the first one orders the example sims
    ranges: dict[str, tuple[float, float]]  # per scalar, in `scalars` order: the DiT's conditioning maps it to [0, 1]
    val_per_cell: int  # >0: this many val sims per cell of equal scalars; 0: data.val_sims at random
    uniform_start: bool  # uniform before the shock arrives: short samples are scored over the trajectory's variance
    lola_from: int | None  # LoLA's autoencoder test scores the original frames from here on; None: no LoLA baseline
    display: Display
    physics: Physics | None  # None: no physics metrics

    def first(self, sid: str) -> float:
        """The first scalar of sim `sid`, rounded to 3 digits."""
        return round(next(iter(self.scalars(sid).values())), 3)


def _srba_scalars(sid: str) -> dict[str, float]:
    """Mach number and bubble count from an id like 005_Mas1.30_sb1_Ax..."""
    return {"mach": float(sid.split("_Mas")[1].split("_")[0]), "bubbles": float(sid.split("_sb")[1].split("_")[0])}


EULERMQ = Spec(
    name="eulermq",
    fields=("density", "momentum_x", "momentum_y", "pressure"),
    vector=("momentum_x", "momentum_y"),  # The Well: axis H = x
    direction=None,
    groups=(("density", "pressure"), ("momentum_x", "momentum_y")),
    log_fields=frozenset({"density", "pressure"}),
    shared_vector_scale=False,
    scalars=lambda sid: {"gamma": parse_gamma(sid)},
    ranges={"gamma": (1.0, 2.0)},  # with margin around the data (1.13-1.76); every eulermq run used it
    val_per_cell=0,
    uniform_start=False,
    lola_from=None,
    display=Display(
        symbols={"density": "ρ", "momentum_x": "m_x", "momentum_y": "m_y", "pressure": "p"},
        frame_dt=0.015,
        time_unit="s",
        slowdown=8.0,
        origin="upper",
        condition=lambda c: f"γ {round(c['gamma'], 3):g}",
        widths=None,
    ),
    physics=None,
)
SRBA_OOOO = Spec(
    name="srba_oooo",
    fields=("pressure", "velocityX", "velocityY", "log_density"),
    vector=("velocityY", "velocityX"),  # rows are y, columns x; the shock runs in +x
    direction=(0.0, 1.0),  # +x = +W
    groups=(("log_density", "pressure"), ("velocityX", "velocityY")),
    log_fields=frozenset(),
    shared_vector_scale=True,
    scalars=_srba_scalars,
    ranges={"mach": (1.0, 2.5), "bubbles": (0.0, 6.0)},  # with margin around the data (1.3-2.1, 1-5)
    val_per_cell=2,
    uniform_start=True,
    lola_from=12,
    display=Display(
        symbols={"pressure": "p", "velocityX": "u", "velocityY": "v", "log_density": "ln ρ"},
        frame_dt=0.7,
        time_unit="µs",
        slowdown=0.17,
        origin="lower",
        condition=lambda c: f"Mach {c['mach']:g}, {c['bubbles']:g} bubble{'s' * (c['bubbles'] != 1)}",
        widths={"pressure": 0.5, "velocityY": 1.0, "density": 0.5},
    ),
    physics=Physics(dx=150.0, density="log_density", pressure="pressure"),  # 1.5e-4 m in µm, frame_dt in µs
)
SPECS = {s.name: s for s in (EULERMQ, SRBA_OOOO)}
Dataset = Literal[tuple(SPECS)]  # pydantic validates it as Literal["eulermq", "srba_oooo"]
