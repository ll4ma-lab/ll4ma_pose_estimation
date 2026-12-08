"""Tracking the known objects from frame to frame, and adding new ones from segmentations.

Each frame, every track is refined by FoundationPose (one batch per model), then checked against
the depth: its object is rendered at the new pose, and each rendered pixel with a depth reading
either supports the pose (the observed depth is the rendered one), contradicts it (the observed
surface is farther: empty space where the object should be) or says nothing (nearer: something in
front of it). A track that is unsupported, or hardly seen, for ``lost_after`` frames in a row is
dropped. Depth can't tell a track whose object was taken away and whose pose sank into the table
from a real object, so each segmentation also confirms the tracks: one whose supporting pixels
aren't in any segment ``unconfirmed_after`` times in a row is dropped.

New objects come from segmentations of earlier frames (the live demo runs ll4ma_perception in the
background): segments already explained by a track in that frame are skipped; the rest are matched
and posed on that frame, and the next step refines them on the current frame.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import torch

from .config import TrackingConfig
from .foundationpose import PreparedFrame
from .frames import Frame, Segmentation
from .structures import ObjectPose


@dataclass
class Track:
    id: int
    name: str
    pose: np.ndarray
    match_score: float = 0.0
    fp_score: float | None = None
    support: float = 1.0  # supporting / judged pixels, last frame
    visible: float = 1.0  # judged / rendered pixels, last frame
    misses: int = 0  # consecutive frames below min_support or min_visible
    unconfirmed: int = 0  # consecutive segmentations that didn't confirm it
    frames: int = 0  # frames tracked

    def to_pose(self) -> ObjectPose:
        return ObjectPose(self.name, self.pose, 0, self.match_score, self.fp_score, self.id)


def depth_support(
    observed: torch.Tensor, rendered: torch.Tensor, tolerance: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """For (N, H, W) rendered depths (0: not drawn) against an (H, W) observed depth (0: none):
    supporting, contradicting and drawn pixel counts (N,), and the supporting pixels (N, H, W)."""
    drawn = rendered > 0
    measured = drawn & (observed[None] > 0)
    diff = observed[None] - rendered
    supports = measured & (diff.abs() <= tolerance)
    contradicts = measured & (diff > tolerance)
    return supports.sum((1, 2)), contradicts.sum((1, 2)), drawn.sum((1, 2)), supports


class MultiObjectTracker:
    """``estimator``: a :class:`~ll4ma_pose_estimation.estimator.PoseEstimator` (its matcher, its
    FoundationPose runner and its object library)."""

    def __init__(self, estimator, config: TrackingConfig | None = None) -> None:
        self.estimator = estimator
        self.runner = estimator.runner
        self.library = estimator.library
        self.config = config or TrackingConfig()
        self.iterations = estimator.config.foundationpose.track_iterations
        self.tracks: list[Track] = []
        self._next_id = 1
        self._supported: dict[int, torch.Tensor] = {}  # track id -> (H, W) bool, last frame

    def poses(self) -> list[ObjectPose]:
        return [t.to_pose() for t in self.tracks]

    def evidence(self) -> dict[int, torch.Tensor]:
        """Each track's supporting pixels in the last frame stepped: give it back to :meth:`add`
        with a segmentation of that frame."""
        return dict(self._supported)

    def step(self, prepared: PreparedFrame) -> list[Track]:
        """Refines every track on this frame and checks it; returns the tracks dropped."""
        cfg = self.config
        frame = prepared.frame
        self._supported = {}
        for name, group in self._by_name(self.tracks).items():
            poses = self.runner.refine(
                name, prepared, np.stack([t.pose for t in group]), self.iterations
            )
            rendered = self.runner.render_depth(name, poses, frame.K, frame.height, frame.width)
            support, contradict, drawn, supported = depth_support(
                prepared.depth, rendered, cfg.support_tolerance
            )
            support, contradict, drawn = (x.cpu().numpy() for x in (support, contradict, drawn))
            for i, track in enumerate(group):
                judged = support[i] + contradict[i]
                track.pose = poses[i]
                track.support = float(support[i] / max(judged, 1))
                track.visible = float(judged / max(drawn[i], 1))
                ok = track.support >= cfg.min_support and track.visible >= cfg.min_visible
                track.misses = 0 if ok else track.misses + 1
                track.frames += 1
                self._supported[track.id] = supported[i]
        dropped = [t for t in self.tracks if t.misses >= cfg.lost_after]
        dropped += self._duplicates([t for t in self.tracks if t not in dropped])
        self.tracks = [t for t in self.tracks if t not in dropped]
        for track in dropped:
            self._supported.pop(track.id, None)
        return dropped

    def add(
        self,
        frame: Frame,
        segmentation: Segmentation,
        evidence: dict[int, torch.Tensor] | None = None,
    ) -> tuple[list[Track], list[Track]]:
        """Updates the tracks from a segmentation of ``frame``; returns the new tracks and the
        dropped ones. ``evidence``: :meth:`evidence` from when ``frame`` was stepped.

        Tracks are checked against the segments (a track whose supporting pixels aren't in any is
        unconfirmed); segments the tracks explain are skipped; the rest are matched and posed on
        ``frame``, and the next :meth:`step` catches them up to the current frame."""
        evidence = evidence or {}
        dropped = self._confirm(segmentation, evidence)
        untracked = self._untracked(segmentation, evidence)
        matches = [m for m in self.estimator.match(frame, untracked) if m.accepted]
        poses = self.estimator.pose(frame, untracked, matches)
        tracks = []
        for pose in poses:
            tracks.append(Track(self._next_id, pose.name, pose.pose, pose.match_score,
                                pose.fp_score))  # fmt: skip
            self._next_id += 1
        self.tracks.extend(tracks)
        return tracks, dropped

    def _confirm(
        self, segmentation: Segmentation, evidence: dict[int, torch.Tensor]
    ) -> list[Track]:
        """Counts the tracks the segmentation doesn't confirm; drops the ones too often so."""
        segmented = segmentation.labels > 0
        for track in self.tracks:
            supported = evidence.get(track.id)
            if supported is None:
                continue
            supported = supported.cpu().numpy()
            count = int(supported.sum())
            if count < 20:  # hidden, or out of view: the depth check's business
                continue
            confirmed = int((supported & segmented).sum()) / count
            ok = confirmed >= self.config.min_confirmed
            track.unconfirmed = 0 if ok else track.unconfirmed + 1
        dropped = [t for t in self.tracks if t.unconfirmed >= self.config.unconfirmed_after]
        self.tracks = [t for t in self.tracks if t not in dropped]
        for track in dropped:
            self._supported.pop(track.id, None)
        return dropped

    def clear(self) -> None:
        self.tracks, self._supported = [], {}

    def _untracked(
        self, segmentation: Segmentation, evidence: dict[int, torch.Tensor]
    ) -> Segmentation:
        """The segmentation without the segments the tracks explain."""
        live = [evidence[t.id] for t in self.tracks if t.id in evidence]
        if not live:
            return segmentation
        explained = torch.stack(live).any(dim=0).cpu().numpy()
        labels = segmentation.labels.copy()
        drop = []
        for label in segmentation.label_ids:
            mask = labels == label
            area = mask.sum()
            if area and (explained & mask).sum() / area > self.config.association_overlap:
                drop.append(label)
        if not drop:
            return segmentation
        labels[np.isin(labels, drop)] = 0
        keep = ~np.isin(segmentation.cloud_labels, drop)
        return Segmentation(
            labels, segmentation.cloud_points[keep], segmentation.cloud_labels[keep]
        )

    def _duplicates(self, tracks: list[Track]) -> list[Track]:
        """Tracks that explain the same observed pixels as a better supported one: one object
        (two surfaces can't both be at one pixel's depth, so stacked objects aren't caught)."""
        tracks = [t for t in tracks if t.id in self._supported]
        if len(tracks) < 2:
            return []
        tracks.sort(key=lambda t: (-t.support, t.id))
        masks = torch.stack([self._supported[t.id] for t in tracks]).flatten(1).float()
        overlap = (masks @ masks.T).cpu().numpy()
        area = np.diag(overlap)
        duplicates, kept = [], []
        for i, track in enumerate(tracks):
            larger = np.maximum(area[kept], area[i])
            if kept and np.any(overlap[kept, i] > self.config.duplicate_overlap * larger):
                duplicates.append(track)
            else:
                kept.append(i)
        return duplicates

    @staticmethod
    def _by_name(items: list) -> dict[str, list]:
        groups: dict[str, list] = defaultdict(list)
        for item in items:
            groups[item.name].append(item)
        return groups
