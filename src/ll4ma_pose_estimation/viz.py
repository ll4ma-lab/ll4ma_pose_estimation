"""Drawing poses: each object's box, axes and name, on its image."""

from __future__ import annotations

import colorsys
import zlib

import cv2
import numpy as np

from .objects import ObjectLibrary
from .structures import ObjectPose

_EDGES = [(0, 1), (1, 3), (3, 2), (2, 0), (4, 5), (5, 7), (7, 6), (6, 4),
          (0, 4), (1, 5), (2, 6), (3, 7)]  # fmt: skip


def color_of(name: str) -> tuple[int, int, int]:
    """A bright RGB color, the same for a name every time."""
    hue = (zlib.crc32(name.encode()) % 360) / 360
    r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 1.0)
    return int(255 * r), int(255 * g), int(255 * b)


def project(points: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (N, 2) of camera-frame points, and which are in front of the camera."""
    z = points[:, 2]
    front = z > 1e-3
    zs = np.where(front, z, 1.0)
    uv = np.stack([points[:, 0] / zs * K[0, 0] + K[0, 2], points[:, 1] / zs * K[1, 1] + K[1, 2]],
                  axis=1)  # fmt: skip
    return uv, front


def draw_poses(
    rgb: np.ndarray,
    K: np.ndarray,
    poses: list[ObjectPose],
    library: ObjectLibrary,
    thickness: int = 2,
) -> np.ndarray:
    """A copy of ``rgb`` with each pose's box (its object's tightest box), axes (x red, y green,
    z blue, at the box's center) and name."""
    image = np.ascontiguousarray(rgb).copy()
    for pose in poses:
        obj = library[pose.name]
        color = color_of(pose.name)
        box_in_camera = pose.pose @ np.linalg.inv(obj.box_from_mesh)
        half = obj.box_extents / 2
        corners = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * half
        uv, front = project(corners @ box_in_camera[:3, :3].T + box_in_camera[:3, 3], K)
        if not front.all():
            continue
        for a, b in _EDGES:
            cv2.line(image, _pt(uv[a]), _pt(uv[b]), color, thickness, cv2.LINE_AA)
        length = max(0.6 * float(half.max()), 0.01)
        axes = np.vstack([np.zeros(3), np.eye(3) * length])
        uv, front = project(axes @ box_in_camera[:3, :3].T + box_in_camera[:3, 3], K)
        if front.all():
            for i, axis_color in enumerate([(255, 0, 0), (0, 255, 0), (0, 0, 255)]):
                cv2.line(image, _pt(uv[0]), _pt(uv[i + 1]), axis_color, thickness, cv2.LINE_AA)
        label = pose.name if pose.track_id is None else f"{pose.name} #{pose.track_id}"
        put_text(image, label, _pt(uv[0] + np.array([8, -8])), color)
    return image


def put_text(
    image: np.ndarray,
    text: str,
    origin: tuple[int, int],
    color: tuple[int, int, int] = (255, 255, 255),
    scale: float = 0.6,
) -> None:
    """Text with a dark outline, in place."""
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def put_lines(image: np.ndarray, lines: list[str]) -> None:
    """Lines of text in the top left, in place."""
    for i, line in enumerate(lines):
        put_text(image, line, (10, 28 + 26 * i), scale=0.7)


def overlay_segments(rgb: np.ndarray, labels: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """``rgb`` with each segment tinted."""
    image = rgb.copy()
    for label in np.unique(labels):
        if label == 0:
            continue
        mask = labels == label
        color = np.array(color_of(f"segment {label}"), dtype=float)
        image[mask] = ((1 - alpha) * image[mask] + alpha * color).astype(np.uint8)
    return image


def _pt(uv: np.ndarray) -> tuple[int, int]:
    return int(round(float(uv[0]))), int(round(float(uv[1])))
