"""Which CAD model each segment is, and roughly where: batched ICP on the GPU.

For every segment and every model at least as long as the segment, ICP runs from 24 starting
orientations: the 24 ways to line the model's principal axes up with the segment's, with the
model's camera-facing surface centered on the segment. All of them run in one batch. Each result is
scored by

- fitness: the share of the segment's points within a tolerance of the model's surface, and
- coverage: the share of the model's camera-facing surface that lands in the segment's mask at the
  observed depth (surface behind the observed one is occluded: not counted).

Fitness rejects a model too small for the segment; coverage rejects one too big. The score is
their product; each segment takes its best model, if that scores at least ``min_score``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from pytorch3d.ops import corresponding_points_alignment, knn_gather, knn_points

from .config import MatchingConfig
from .frames import Frame, Segmentation
from .objects import ObjectLibrary


@dataclass
class Match:
    """A segment's best object. ``scores``: the best score of every object tried.
    ``accepted``: the segment is that object.

    By shape (:class:`CadMatcher`): ``pose`` the CAD model in the camera, 4x4, and the score is
    fitness x coverage. By look (:class:`~ll4ma_pose_estimation.appearance.AppearanceMatcher`): no
    pose, and the score is a similarity. With both, ``image`` holds the look's match.
    """

    label: int
    name: str
    pose: np.ndarray | None
    score: float
    fitness: float
    coverage: float
    accepted: bool
    scores: dict[str, float] = field(default_factory=dict)
    image: Match | None = None


def rotation_group() -> np.ndarray:
    """The 24 rotations that map the coordinate axes to themselves: signed permutations, det +1."""
    rotations = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            R[range(3), perm] = signs
            if np.linalg.det(R) > 0:
                rotations.append(R)
    return np.stack(rotations)


def principal_frames(points: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Centroids (B, 3), principal axes as right-handed columns, largest first (B, 3, 3), and the
    spread along the first axis, 2nd to 98th percentile (B,), of (B, N, 3) points."""
    centroids = points.mean(dim=1)
    centered = points - centroids[:, None]
    cov = centered.transpose(1, 2) @ centered / points.shape[1]
    _, vectors = torch.linalg.eigh(cov)  # ascending
    axes = vectors.flip(-1)
    flip = torch.ones(len(points), 3, device=points.device)
    flip[:, 2] = torch.sign(torch.det(axes))
    axes = axes * flip[:, None, :]
    along = (centered @ axes[:, :, 0:1])[..., 0]
    spread = torch.quantile(along, 0.98, dim=1) - torch.quantile(along, 0.02, dim=1)
    return centroids, axes, spread


class CadMatcher:
    def __init__(
        self, library: ObjectLibrary, config: MatchingConfig | None = None, device: str = "cuda"
    ) -> None:
        self.library = library
        self.config = config or MatchingConfig()
        self.device = torch.device(device)
        models = list(library)
        self.names = [m.name for m in models]
        samples = [_sample(len(m.points), self.config.model_points) for m in models]
        self.points = self._tensor(
            np.stack([m.points[i] for m, i in zip(models, samples, strict=True)])
        )
        self.normals = self._tensor(
            np.stack([m.normals[i] for m, i in zip(models, samples, strict=True)])
        )
        self.diameters = self._tensor([m.diameter for m in models])
        self.tolerances = torch.clamp(
            self.diameters * self.config.inlier_diameter_fraction, min=self.config.inlier_distance
        )
        _, self.axes, _ = principal_frames(self.points)
        self.group = self._tensor(rotation_group())

    def _tensor(self, values) -> torch.Tensor:
        return torch.as_tensor(np.asarray(values), dtype=torch.float32, device=self.device)

    @torch.no_grad()
    def match(self, frame: Frame, segmentation: Segmentation) -> list[Match]:
        """Every segment with enough points and a model at least its size, with its best model."""
        cfg = self.config
        clouds = {}
        for label in usable_segments(segmentation, cfg):
            points = segmentation.points(label)
            inner = points[_away_from_edge(points, segmentation.mask(label), frame.K, cfg.edge_px)]
            clouds[label] = inner if len(inner) >= cfg.min_segment_points else points
        if not clouds:
            return []
        labels = list(clouds)
        segments = self._tensor(np.stack([
            points[_sample(len(points), cfg.segment_points, seed=label)]
            for label, points in clouds.items()
        ]))  # fmt: skip
        centroids, axes, spread = principal_frames(segments)

        # Pairs (segment, model) where the model can be the segment, then 24 starts each.
        fits = spread[:, None] <= self.diameters[None] + cfg.extent_margin
        seg_idx, model_idx = torch.nonzero(fits, as_tuple=True)
        if len(seg_idx) == 0:
            return []
        G = len(self.group)
        seg_b = seg_idx.repeat_interleave(G)
        model_b = model_idx.repeat_interleave(G)
        R = axes[seg_b] @ self.group.repeat(len(seg_idx), 1, 1) @ self.axes[model_b].transpose(1, 2)
        t = self._initial_translations(R, centroids[seg_b], model_b)

        R, t, fitness = self._icp(segments[seg_b], model_b, R, t)
        coverage = self._coverage(frame, segmentation, labels, seg_b, model_b, R, t)
        score = (fitness * coverage).reshape(len(seg_idx), G)
        best = score.argmax(dim=1)
        rows = torch.arange(len(seg_idx), device=self.device) * G + best

        poses = torch.eye(4, device=self.device).repeat(len(rows), 1, 1)
        poses[:, :3, :3] = R[rows]
        poses[:, :3, 3] = t[rows]
        poses, pair_score = poses.cpu().numpy().astype(float), score.max(dim=1).values.cpu().numpy()
        fitness, coverage = fitness[rows].cpu().numpy(), coverage[rows].cpu().numpy()

        matches = []
        seg_idx, model_idx = seg_idx.cpu().numpy(), model_idx.cpu().numpy()
        for s, label in enumerate(labels):
            pairs = np.flatnonzero(seg_idx == s)
            if len(pairs) == 0:
                continue
            q = pairs[np.argmax(pair_score[pairs])]
            matches.append(Match(
                label=int(label),
                name=self.names[model_idx[q]],
                pose=poses[q],
                score=float(pair_score[q]),
                fitness=float(fitness[q]),
                coverage=float(coverage[q]),
                accepted=bool(pair_score[q] >= cfg.min_score),
                scores={self.names[model_idx[p]]: float(pair_score[p]) for p in pairs},
            ))  # fmt: skip
        return matches

    def _initial_translations(
        self, R: torch.Tensor, centroids: torch.Tensor, model_b: torch.Tensor
    ) -> torch.Tensor:
        """Puts the centroid of the model's camera-facing surface on the segment's centroid."""
        view = F.normalize(centroids, dim=-1)
        normals = self.normals[model_b] @ R.transpose(1, 2)
        facing = ((normals * view[:, None]).sum(-1) < 0).float()
        facing = torch.where(facing.sum(1, keepdim=True) > 0, facing, torch.ones_like(facing))
        visible = (self.points[model_b] * facing[..., None]).sum(1) / facing.sum(1, keepdim=True)
        return centroids - (R @ visible[..., None])[..., 0]

    def _icp(
        self, segments: torch.Tensor, model_b: torch.Tensor, R: torch.Tensor, t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Trimmed point-to-point ICP of the segments' points onto the models: correspondences
        farther than a radius that shrinks from the model's diameter to 3x the tolerance are
        ignored. Returns the poses (model in camera) and their fitness."""
        models = self.points[model_b]
        tolerance = self.tolerances[model_b]
        radius0 = self.diameters[model_b]
        iterations = self.config.icp_iterations
        for it in range(iterations):
            in_model = (segments - t[:, None]) @ R  # R^T (x - t), as rows
            nearest = knn_points(in_model, models, K=1)
            targets = knn_gather(models, nearest.idx)[:, :, 0]
            a = it / max(iterations - 1, 1)
            radius = (1 - a) * radius0 + a * 3 * tolerance
            weights = (nearest.dists[..., 0] < (radius**2)[:, None]).float()
            weights = torch.where(
                weights.sum(1, keepdim=True) >= 3, weights, torch.ones_like(weights)
            )
            # The model's points onto the camera's: camera = model @ R_row + T.
            fit = corresponding_points_alignment(targets, segments, weights=weights)
            R, t = fit.R.transpose(1, 2), fit.T
        in_model = (segments - t[:, None]) @ R
        dists = knn_points(in_model, models, K=1).dists[..., 0]
        fitness = (dists < (tolerance**2)[:, None]).float().mean(dim=1)
        return R, t, fitness

    def _coverage(
        self,
        frame: Frame,
        segmentation: Segmentation,
        labels: list[int],
        seg_b: torch.Tensor,
        model_b: torch.Tensor,
        R: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        cfg = self.config
        H, W = frame.height, frame.width
        label_image = torch.as_tensor(segmentation.labels, device=self.device)
        ids = torch.as_tensor(labels, device=self.device)
        masks = (label_image[None] == ids[:, None, None]).float()[:, None]
        r = cfg.mask_dilation_px
        if r > 0:
            masks = F.max_pool2d(masks, 2 * r + 1, stride=1, padding=r)
        masks = masks[:, 0] > 0
        depth = torch.as_tensor(frame.depth, device=self.device)
        K = frame.K

        points = self.points[model_b] @ R.transpose(1, 2) + t[:, None]
        normals = self.normals[model_b] @ R.transpose(1, 2)
        z = points[..., 2]
        facing = ((normals * points).sum(-1) < 0) & (z > 1e-3)
        zs = torch.clamp(z, min=1e-3)
        u = torch.round(points[..., 0] / zs * K[0, 0] + K[0, 2]).long()
        v = torch.round(points[..., 1] / zs * K[1, 1] + K[1, 2]).long()
        inside = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v = u.clamp(0, W - 1), v.clamp(0, H - 1)
        observed = depth[v, u]
        in_mask = masks[seg_b[:, None], v, u]
        measured = observed > 0
        # Behind the observed surface: hidden by another object, or by this one (its far side,
        # or faces inside a mesh made of pieces). Fitness rejects a model behind the segment.
        occluded = measured & (observed < z - cfg.depth_tolerance)
        counted = facing & inside & ~occluded
        agrees = ~measured | ((observed - z).abs() <= cfg.depth_tolerance)
        covered = counted & in_mask & agrees
        return covered.sum(1) / torch.clamp(counted.sum(1), min=1)


def usable_segments(segmentation: Segmentation, config: MatchingConfig) -> list[int]:
    """The segments worth matching: enough points, not too near (bad depth), not cut off by the
    image's edge."""
    labels = []
    for label in segmentation.label_ids:
        points = segmentation.points(label)
        if len(points) < config.min_segment_points or np.median(points[:, 2]) < config.min_depth:
            continue
        if _at_border(segmentation.mask(label), config.border_px):
            continue
        labels.append(int(label))
    return labels


def _at_border(mask: np.ndarray, border_px: int) -> bool:
    """Whether a mask comes within border_px of the image's edge."""
    b = border_px
    if b <= 0:
        return False
    return bool(mask[:b].any() or mask[-b:].any() or mask[:, :b].any() or mask[:, -b:].any())


def _away_from_edge(points: np.ndarray, mask: np.ndarray, K: np.ndarray, edge_px: int
                    ) -> np.ndarray:  # fmt: skip
    """Which of a segment's points (camera frame) fall more than edge_px inside its mask."""
    if edge_px <= 0 or len(points) == 0:
        return np.ones(len(points), bool)
    ys, xs = np.nonzero(mask)
    if len(ys) == 0:
        return np.zeros(len(points), bool)
    y0, x0 = ys.min(), xs.min()
    crop = np.pad(mask[y0 : ys.max() + 1, x0 : xs.max() + 1], 1).astype(np.uint8)
    distance = cv2.distanceTransform(crop, cv2.DIST_L2, 3)
    z = np.maximum(points[:, 2], 1e-6)
    u = np.round(points[:, 0] / z * K[0, 0] + K[0, 2]).astype(int) - x0 + 1
    v = np.round(points[:, 1] / z * K[1, 1] + K[1, 2]).astype(int) - y0 + 1
    inside = (u >= 0) & (u < crop.shape[1]) & (v >= 0) & (v < crop.shape[0])
    keep = np.zeros(len(points), bool)
    keep[inside] = distance[v[inside], u[inside]] > edge_px
    return keep


def _sample(count: int, n: int, seed: int = 0) -> np.ndarray:
    """Exactly n indices into count items: a random subset, or all of them repeated to fill."""
    rng = np.random.default_rng(seed)
    if count >= n:
        return rng.choice(count, n, replace=False)
    return np.concatenate([np.arange(count), rng.choice(count, n - count, replace=True)])
