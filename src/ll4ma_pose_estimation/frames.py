"""The inputs: an RGB-D frame and ll4ma_perception's segmentation of it.

:func:`load_frame_folder` reads a frame ll4ma_perception saved (``ll4ma-perception realsense-demo
--save DIR`` writes ``DIR/<stamp>/bundle/`` and ``DIR/<stamp>/result/``) without importing it.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass
class Frame:
    """``rgb`` (H, W, 3) uint8; ``depth`` (H, W) float32 m registered to it, 0 where none;
    ``K`` its 3x3 camera matrix (OpenCV axes)."""

    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray

    def __post_init__(self) -> None:
        self.rgb = np.ascontiguousarray(self.rgb, dtype=np.uint8)
        self.depth = np.nan_to_num(np.asarray(self.depth, dtype=np.float32), nan=0.0, posinf=0.0)
        self.K = np.asarray(self.K, dtype=np.float64).reshape(3, 3)
        if self.rgb.shape[:2] != self.depth.shape or self.rgb.ndim != 3:
            raise ValueError(f"rgb {self.rgb.shape} and depth {self.depth.shape} don't match")

    @property
    def height(self) -> int:
        return self.depth.shape[0]

    @property
    def width(self) -> int:
        return self.depth.shape[1]

    @property
    def intrinsics(self) -> list[float]:
        """[fx, fy, cx, cy, width, height]"""
        K = self.K
        return [K[0, 0], K[1, 1], K[0, 2], K[1, 2], float(self.width), float(self.height)]


@dataclass
class Segmentation:
    """``labels`` (H, W): 0 the background, 1..K one per segment. ``cloud_points`` (N, 3) m and
    ``cloud_labels`` (N,): the segments' points (from slightly eroded masks, as ll4ma_perception
    builds them), in the frame's camera."""

    labels: np.ndarray
    cloud_points: np.ndarray
    cloud_labels: np.ndarray

    def __post_init__(self) -> None:
        self.labels = np.asarray(self.labels).astype(np.int32, copy=False)
        self.cloud_points = np.asarray(self.cloud_points, dtype=np.float32).reshape(-1, 3)
        self.cloud_labels = np.asarray(self.cloud_labels, dtype=np.int32).reshape(-1)
        if len(self.cloud_points) != len(self.cloud_labels):
            raise ValueError("cloud_points and cloud_labels must have the same length")

    @property
    def label_ids(self) -> list[int]:
        """The segments, by label, that have points."""
        return [int(i) for i in np.unique(self.cloud_labels) if i != 0]

    def mask(self, label: int) -> np.ndarray:
        return self.labels == label

    def points(self, label: int) -> np.ndarray:
        return self.cloud_points[self.cloud_labels == label]


def load_frame_folder(path: str | Path) -> tuple[Frame, Segmentation]:
    """A frame folder from ll4ma_perception: ``bundle/`` (the camera's images and
    ``calibration.yaml``) and ``result/`` (``labels.png``, ``depth.png``, ``cloud.ply``).

    The depth is the result's: the one the segmentation used, in the color camera.
    """
    path = Path(path)
    bundle, result = path / "bundle", path / "result"
    for folder in (bundle, result):
        if not folder.is_dir():
            raise FileNotFoundError(f"{folder} is missing: {path} isn't an ll4ma_perception frame")
    with open(bundle / "calibration.yaml") as f:
        calibration = yaml.safe_load(f)
    if (bundle / "color.png").exists():
        rgb = cv2.cvtColor(_imread(bundle / "color.png", cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        intrinsics = calibration["color_intrinsics"]
    else:  # no color camera: ll4ma_perception segmented the left IR image
        gray = _imread(bundle / "left.png", cv2.IMREAD_GRAYSCALE)
        rgb = np.repeat(gray[..., None], 3, axis=2)
        intrinsics = calibration["stereo"]["intrinsics"]
    K = np.array(
        [
            [intrinsics["fx"], 0, intrinsics["cx"]],
            [0, intrinsics["fy"], intrinsics["cy"]],
            [0, 0, 1],
        ]
    )
    depth = _imread(result / "depth.png", cv2.IMREAD_UNCHANGED)
    if depth.dtype != np.uint16:
        raise ValueError(f"{result / 'depth.png'}: expected a 16-bit depth PNG in mm")
    labels = _imread(result / "labels.png", cv2.IMREAD_UNCHANGED)
    cloud = read_ply(result / "cloud.ply")
    frame = Frame(rgb, depth.astype(np.float32) / 1000.0, K)
    if labels.shape != frame.depth.shape:
        raise ValueError(f"labels {labels.shape} and depth {frame.depth.shape} don't match")
    points = np.stack([cloud["x"], cloud["y"], cloud["z"]], axis=1)
    return frame, Segmentation(labels, points, cloud["label"])


_PLY_TYPES = {
    "char": "i1", "uchar": "u1", "int8": "i1", "uint8": "u1",
    "short": "i2", "ushort": "u2", "int16": "i2", "uint16": "u2",
    "int": "i4", "uint": "u4", "int32": "i4", "uint32": "u4",
    "float": "f4", "float32": "f4", "double": "f8", "float64": "f8",
}  # fmt: skip


def read_ply(path: str | Path) -> np.ndarray:
    """The vertices of a binary little-endian PLY with only scalar vertex properties, as a
    structured array (ll4ma_perception's ``cloud.ply``: x y z red green blue label)."""
    data = Path(path).read_bytes()
    end = data.find(b"end_header\n")
    if not data.startswith(b"ply") or end < 0:
        raise ValueError(f"{path}: not a PLY file")
    header = data[:end].decode("ascii").splitlines()
    if "format binary_little_endian 1.0" not in header:
        raise ValueError(f"{path}: only binary little-endian PLY is supported")
    fields, count, element = [], 0, None
    for line in header:
        words = line.split()
        if words[:1] == ["element"]:
            if words[1] == "vertex":
                count = int(words[2])
            elif element is None:  # the vertices must come first: they're read from the start
                raise ValueError(f"{path}: the vertex element must come first")
            element = words[1]
        elif words[:1] == ["property"] and element == "vertex":
            if words[1] == "list":
                raise ValueError(f"{path}: list properties aren't supported")
            fields.append((words[2], "<" + _PLY_TYPES[words[1]]))
    vertices = np.frombuffer(data, dtype=np.dtype(fields), count=count, offset=end + 11)
    missing = {"x", "y", "z", "label"} - set(vertices.dtype.names or ())
    if missing:
        raise ValueError(f"{path}: no {sorted(missing)} property")
    return vertices


def _imread(path: Path, flags: int) -> np.ndarray:
    image = cv2.imread(str(path), flags)
    if image is None:
        raise FileNotFoundError(f"could not read {path}")
    return image
