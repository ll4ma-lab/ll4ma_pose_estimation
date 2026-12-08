"""Synthetic RGB-D scenes for the CPU tests: objects on a table, z-buffered point splats."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

from ll4ma_pose_estimation.frames import Frame, Segmentation
from ll4ma_pose_estimation.objects import ObjectLibrary

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
LOGS = EXAMPLES / "lincoln_logs" / "objects.yaml"
K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
H, W = 480, 640
TABLE_DEPTH = 0.55  # m, the table's plane z = this (the camera looks straight down)


def lie_flat(x: float, y: float, yaw: float, height: float, roll: float = 0.0) -> np.ndarray:
    """A pose for an object lying on the table, its center `height` above it (the camera looks
    straight down: z is away from the camera, toward the table)."""
    c, s = np.cos(yaw), np.sin(yaw)
    Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
    cr, sr = np.cos(roll), np.sin(roll)
    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    pose = np.eye(4)
    pose[:3, :3] = Rz @ Rx
    pose[:3, 3] = [x, y, TABLE_DEPTH - height]
    return pose


def render(
    meshes: list[trimesh.Trimesh],
    poses: list[np.ndarray],
    noise: float = 0.001,
    erode: int = 2,
    seed: int = 0,
    table: bool = True,
) -> tuple[Frame, Segmentation]:
    """Each mesh at its pose over a table (or alone: depth 0 elsewhere); label i + 1 for mesh i.
    The cloud is the objects' pixels away from their masks' edges, as ll4ma_perception builds
    it."""
    rng = np.random.default_rng(seed)
    depth = np.full((H, W), np.inf)
    labels = np.zeros((H, W), np.int32)
    if table:  # the plane z = TABLE_DEPTH
        depth[:] = TABLE_DEPTH
    for i, (mesh, pose) in enumerate(zip(meshes, poses, strict=True)):
        points, faces = trimesh.sample.sample_surface_even(mesh, 400_000, seed=seed + i)
        normals = mesh.face_normals[faces]
        cam = points @ pose[:3, :3].T + pose[:3, 3]
        facing = ((normals @ pose[:3, :3].T) * cam).sum(-1) < 0
        cam = cam[facing]
        u = np.round(cam[:, 0] / cam[:, 2] * K[0, 0] + K[0, 2]).astype(int)
        v = np.round(cam[:, 1] / cam[:, 2] * K[1, 1] + K[1, 2]).astype(int)
        ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        u, v, z = u[ok], v[ok], cam[ok, 2]
        order = np.argsort(-z)  # nearest last: it wins
        u, v, z = u[order], v[order], z[order]
        nearer = z < depth[v, u]
        u, v, z = u[nearer], v[nearer], z[nearer]
        depth[v, u] = z
        labels[v, u] = i + 1
    depth = np.where(np.isfinite(depth), depth + rng.normal(0, noise, depth.shape), 0.0)
    rgb = np.full((H, W, 3), 90, np.uint8)
    rgb[labels > 0] = (170, 120, 70)
    eroded = np.zeros_like(labels)
    for label in range(1, len(meshes) + 1):
        eroded[_erode(labels == label, erode)] = label
    v, u = np.nonzero(eroded)
    z = depth[v, u]
    cloud = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)
    frame = Frame(rgb, depth.astype(np.float32), K)
    return frame, Segmentation(labels, cloud, eroded[v, u])


def logs() -> ObjectLibrary:
    return ObjectLibrary.from_yaml(LOGS)


def _erode(mask: np.ndarray, r: int) -> np.ndarray:
    import cv2

    if r <= 0:
        return mask
    kernel = np.ones((2 * r + 1, 2 * r + 1), np.uint8)
    return cv2.erode(mask.astype(np.uint8), kernel, borderType=cv2.BORDER_CONSTANT) > 0
