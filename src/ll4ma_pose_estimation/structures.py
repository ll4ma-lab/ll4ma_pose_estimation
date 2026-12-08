"""What pose estimation returns."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class ObjectPose:
    """One known object's pose: ``pose`` is the object (its CAD frame) in the camera, 4x4, m,
    OpenCV axes (x right, y down, z forward).

    ``label`` is the segment it came from (0 for a tracked pose), ``match_score`` the CAD match
    (fit x coverage, 0..1), ``fp_score`` FoundationPose's registration score (None when refined).
    """

    name: str
    pose: np.ndarray
    label: int = 0
    match_score: float = 0.0
    fp_score: float | None = None
    track_id: int | None = None

    @property
    def position(self) -> np.ndarray:
        return self.pose[:3, 3]

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "track_id": self.track_id,
            "label": int(self.label),
            "position": [float(v) for v in self.position],
            "quaternion_xyzw": [float(v) for v in matrix_to_quaternion(self.pose[:3, :3])],
            "matrix": [[float(v) for v in row] for row in self.pose],
            "match_score": float(self.match_score),
            "fp_score": None if self.fp_score is None else float(self.fp_score),
        }


def matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """(x, y, z, w) of a rotation matrix, w >= 0."""
    R = np.asarray(R, dtype=float)
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2
    x = np.copysign(x, R[2, 1] - R[1, 2])
    y = np.copysign(y, R[0, 2] - R[2, 0])
    z = np.copysign(z, R[1, 0] - R[0, 1])
    q = np.array([x, y, z, w])
    return q / np.linalg.norm(q)
