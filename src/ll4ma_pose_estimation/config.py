"""Configuration dataclasses, loaded from YAML (unknown keys fail loudly, as in ll4ma_perception)."""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TypeVar

import yaml

T = TypeVar("T")


@dataclass(frozen=True)
class MatchingConfig:
    """Which CAD model each segment is: batched ICP from 24 starts, scored by fit and coverage."""

    segment_points: int = 500  # each segment's cloud is resampled to this many points
    model_points: int = 1000  # surface samples per CAD model
    icp_iterations: int = 30
    # A segment point fits the model within max(inlier_distance, inlier_diameter_fraction * the
    # model's diameter), m.
    inlier_distance: float = 0.005
    inlier_diameter_fraction: float = 0.03
    # A model is tried only if it is at least as long as the segment, less this margin, m: a
    # partial view of an object is never longer than the object.
    extent_margin: float = 0.01
    mask_dilation_px: int = 3  # tolerance at the mask's edge when checking coverage
    min_score: float = 0.5  # fit x coverage below this: the segment is none of the models
    min_segment_points: int = 50


@dataclass(frozen=True)
class FoundationPoseConfig:
    # "register": FoundationPose's own search from the mask (robust). "refine": its refiner from
    # the ICP pose (faster, only as good as ICP's start).
    mode: str = "register"
    register_iterations: int = 5
    refine_iterations: int = 5
    track_iterations: int = 2
    tint_bare_meshes: bool = True  # color a mesh without texture or colors from the mask

    def __post_init__(self) -> None:
        if self.mode not in ("register", "refine"):
            raise ValueError(f"foundationpose.mode must be 'register' or 'refine', got {self.mode!r}")


@dataclass(frozen=True)
class TrackingConfig:
    redetect_every: int = 15  # frames between segmentations (also on start and on a lost track)
    # A rendered pixel supports the pose if the observed depth is within this of it, and
    # contradicts it if the observed depth is farther by more (nearer: an occluder, ignored), m.
    support_tolerance: float = 0.01
    min_support: float = 0.5
    lost_after: int = 10  # consecutive frames below min_support before a track is dropped
    # A detection is an object already tracked if it is the same model and within this fraction
    # of its diameter of the track.
    association_fraction: float = 0.5


@dataclass(frozen=True)
class PerceptionConfig:
    """The ll4ma_perception worker (live segmentation)."""

    # Its Python: this, else $LL4MA_PERCEPTION_PYTHON, else ../ll4ma_perception/.venv/bin/python
    # beside this checkout.
    python: str | None = None
    config: str | None = None  # an ll4ma_perception pipeline YAML (None: its defaults)


@dataclass(frozen=True)
class PoseConfig:
    matching: MatchingConfig = field(default_factory=MatchingConfig)
    foundationpose: FoundationPoseConfig = field(default_factory=FoundationPoseConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)
    perception: PerceptionConfig = field(default_factory=PerceptionConfig)
    device: str = "cuda"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PoseConfig:
        return _from_dict(cls, data)

    @classmethod
    def from_yaml(cls, path: str | Path) -> PoseConfig:
        with open(path) as f:
            return cls.from_dict(yaml.safe_load(f) or {})

    @classmethod
    def load(cls, path: str | Path | None) -> PoseConfig:
        return cls() if path is None else cls.from_yaml(path)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    def replace(self, **changes: Any) -> PoseConfig:
        return dataclasses.replace(self, **changes)


def _from_dict(cls: type[T], data: dict[str, Any]) -> T:
    fields = {f.name: f for f in dataclasses.fields(cls)}
    unknown = set(data) - set(fields)
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        default = fields[name].default_factory  # type: ignore[misc]
        if isinstance(default, type) and dataclasses.is_dataclass(default):
            value = _from_dict(default, value or {})
        kwargs[name] = value
    return cls(**kwargs)
