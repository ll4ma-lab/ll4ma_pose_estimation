"""Poses of the known objects in one frame: match segments to CAD models, then FoundationPose."""

from __future__ import annotations

from collections import defaultdict

import cv2
import numpy as np

from .config import PoseConfig
from .foundationpose import FoundationPoseRunner, PreparedFrame
from .frames import Frame, Segmentation
from .matching import CadMatcher, Match
from .objects import ObjectLibrary
from .structures import ObjectPose
from .tracker import depth_support


class PoseEstimator:
    """``estimate(frame, segmentation)``: each segment that is one of the known objects, posed.

    With ``foundationpose.mode`` "register" (the default), FoundationPose searches for the object
    in the segment's mask; with "refine", its refiner starts from the matching's pose. Either way
    the pose must explain its own segment; a registration that doesn't falls back to refining.
    """

    def __init__(
        self,
        library: ObjectLibrary,
        config: PoseConfig | None = None,
        runner: FoundationPoseRunner | None = None,
        verbose: bool = False,
    ) -> None:
        self.library = library
        self.config = config or PoseConfig()
        self.matcher = CadMatcher(library, self.config.matching, self.config.device)
        self.runner = runner or FoundationPoseRunner(
            library, self.config.foundationpose, verbose=verbose
        )

    def estimate(self, frame: Frame, segmentation: Segmentation) -> list[ObjectPose]:
        matches = [m for m in self.match(frame, segmentation) if m.accepted]
        return self.pose(frame, segmentation, matches)

    def match(self, frame: Frame, segmentation: Segmentation) -> list[Match]:
        """Every segment's best model, accepted or not (see ``Match.accepted``)."""
        return self.matcher.match(frame, segmentation)

    def pose(
        self, frame: Frame, segmentation: Segmentation, matches: list[Match]
    ) -> list[ObjectPose]:
        """FoundationPose's pose for each match, checked against its segment (see
        ``FoundationPoseConfig.min_consistency``)."""
        fp = self.config.foundationpose
        prepared = self.runner.prepare(frame)
        by_name: dict[str, list[Match]] = defaultdict(list)
        for match in matches:
            by_name[match.name].append(match)
        poses = []
        for name, group in by_name.items():
            if fp.mode == "refine":
                candidates = [[p] for p in self._refine(name, group, segmentation, prepared)]
            else:
                candidates = [self._register(m, segmentation, frame) for m in group]
            for match, tried in zip(group, candidates, strict=True):
                mask = segmentation.mask(match.label)
                scored = [(self.consistency(p, mask, prepared), p) for p in tried]
                if fp.mode == "register" and all(c < fp.min_consistency for c, _ in scored):
                    # It slid onto a look-alike beside it, or the mask had no depth.
                    (refined,) = self._refine(name, [match], segmentation, prepared)
                    scored.append((self.consistency(refined, mask, prepared), refined))
                best, pose = max(scored, key=lambda cp: cp[0], default=(0.0, None))
                if pose is not None and best >= fp.min_consistency:
                    poses.append(pose)
        return poses

    def consistency(self, pose: ObjectPose, mask: np.ndarray, prepared: PreparedFrame) -> float:
        """The share of the pixels where the pose's rendered surface meets the observed depth that
        are in ``mask`` (dilated a little)."""
        frame = prepared.frame
        rendered = self.runner.render_depth(pose.name, pose.pose[None], frame.K, frame.height,
                                            frame.width)  # fmt: skip
        _, _, _, supported = depth_support(
            prepared.depth, rendered, self.config.tracking.support_tolerance
        )
        supported = supported[0].cpu().numpy()
        count = supported.sum()
        if count == 0:
            return 0.0
        r = self.config.matching.mask_dilation_px
        kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
        inside = cv2.dilate(mask.astype(np.uint8), kernel) > 0
        return float((supported & inside).sum() / count)

    def _register(self, match: Match, segmentation: Segmentation, frame: Frame) -> list[ObjectPose]:
        """FoundationPose's search in the match's mask: one pose, or none if the mask has too
        little depth."""
        result = self.runner.register(match.name, frame, segmentation.mask(match.label))
        if result is None:
            return []
        pose, score = result
        return [ObjectPose(match.name, pose, match.label, match.score, score)]

    def _refine(
        self,
        name: str,
        matches: list[Match],
        segmentation: Segmentation,
        prepared: PreparedFrame,
    ) -> list[ObjectPose]:
        """The matches' poses through FoundationPose's refiner (one batch)."""
        fp = self.config.foundationpose
        if fp.tint_bare_meshes and self.library[name].bare:
            pixels = np.isin(segmentation.labels, [m.label for m in matches])
            if pixels.any():
                self.runner.tint(name, prepared.frame.rgb, pixels)
        refined = self.runner.refine(
            name, prepared, np.stack([m.pose for m in matches]), fp.refine_iterations
        )
        return [
            ObjectPose(name, pose, m.label, m.score, None)
            for m, pose in zip(matches, refined, strict=True)
        ]
