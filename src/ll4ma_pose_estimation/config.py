"""Configuration dataclasses, loaded from YAML (unknown keys fail, as in ll4ma_perception)."""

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
    # Segment points this close to the mask's edge are left out, px: masks bleed onto the table.
    edge_px: int = 3
    model_points: int = 1000  # surface samples per CAD model
    icp_iterations: int = 30
    # A segment point fits the model within max(inlier_distance, inlier_diameter_fraction * the
    # model's diameter), m.
    inlier_distance: float = 0.005
    inlier_diameter_fraction: float = 0.03
    # A model is tried only if the segment's length is at most its diameter plus this margin, m:
    # a view of an object is never longer than the object.
    extent_margin: float = 0.01
    # Coverage: the share of the model's camera-facing surface that lands in the segment's mask
    # (dilated by mask_dilation_px) at the observed depth (within depth_tolerance, m). Surface
    # behind the observed one is occluded and doesn't count.
    mask_dilation_px: int = 3
    depth_tolerance: float = 0.01
    min_score: float = 0.7  # fit x coverage below this: the segment is none of the models
    min_segment_points: int = 50
    # Segments nearer than this (median depth, m) are skipped: below a RealSense's minimum range,
    # their depth is noise.
    min_depth: float = 0.2
    # Segments whose mask comes within this many px of the image's edge are skipped: cut off, they
    # look shorter than they are (a cut 2-notch log fits a 1-notch one). 0 keeps them.
    border_px: int = 2


@dataclass(frozen=True)
class FoundationPoseConfig:
    # "register": FoundationPose's own search from the mask (robust). "refine": its refiner from
    # the ICP pose (faster, only as good as ICP's start).
    mode: str = "register"
    register_iterations: int = 5
    refine_iterations: int = 5
    track_iterations: int = 2
    tint_bare_meshes: bool = True  # color a mesh without texture or colors from the mask
    # A pose must explain its own segment: at least this share of the pixels where its rendered
    # surface meets the observed depth must be in the segment's mask. A registration that isn't
    # (it slid onto a look-alike next to it) is replaced by the CAD match refined; a segment whose
    # poses both fail gets none.
    min_consistency: float = 0.5

    def __post_init__(self) -> None:
        if self.mode not in ("register", "refine"):
            raise ValueError(
                f"foundationpose.mode must be 'register' or 'refine', got {self.mode!r}"
            )


@dataclass(frozen=True)
class TrackingConfig:
    redetect_every: int = 15  # frames between segmentations (also on start and on a lost track)
    # A pixel of a track's rendered object supports its pose if the observed depth is within this
    # of the rendered depth, and contradicts it if the observed depth is farther by more (nearer:
    # something in front, ignored), m.
    support_tolerance: float = 0.01
    min_support: float = 0.5  # supporting / (supporting + contradicting) pixels
    min_visible: float = 0.1  # judged (supporting or contradicting) / rendered pixels
    lost_after: int = 10  # consecutive frames below either before a track is dropped
    # A segment is an object already tracked if this share of its pixels support a track (the
    # track's rendered surface is there, at the observed depth) in the frame that was segmented.
    association_overlap: float = 0.5
    # Depth can't tell an object from its ghost sunk into the table it was on, but the
    # segmentation can: a track is confirmed by a segmentation if this share of its supporting
    # pixels are in segments, and dropped after unconfirmed_after unconfirmed ones in a row.
    min_confirmed: float = 0.5
    unconfirmed_after: int = 2
    # Two tracks (of any models) that both explain this share of the larger one's supporting
    # pixels are one object: the less supported one is dropped.
    duplicate_overlap: float = 0.5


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
