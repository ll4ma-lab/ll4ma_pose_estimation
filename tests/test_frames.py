from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import yaml

from ll4ma_pose_estimation import Frame, Segmentation, load_frame_folder
from ll4ma_pose_estimation.frames import read_ply

# ll4ma_perception's own sample (read only): a D4xx frame it saved, with its result.
SAMPLE = Path(__file__).resolve().parents[2] / "ll4ma_perception/tests/data/sample_bundle/00000"


@pytest.mark.skipif(not SAMPLE.exists(), reason="no ll4ma_perception checkout beside this one")
def test_load_ll4ma_perception_frame():
    frame, seg = load_frame_folder(SAMPLE)
    calibration = yaml.safe_load((SAMPLE / "bundle/calibration.yaml").read_text())
    c = calibration["color_intrinsics"]
    assert frame.rgb.shape == (c["height"], c["width"], 3) and frame.rgb.dtype == np.uint8
    assert np.allclose(frame.K, [[c["fx"], 0, c["cx"]], [0, c["fy"], c["cy"]], [0, 0, 1]])
    assert frame.depth.dtype == np.float32 and 0.1 < np.median(frame.depth[frame.depth > 0]) < 3
    assert seg.labels.shape == frame.depth.shape
    assert len(seg.label_ids) > 0
    assert set(seg.label_ids) <= set(np.unique(seg.labels).tolist())
    # Each cloud point back-projects to a pixel of its own segment.
    points, labels = seg.cloud_points, seg.cloud_labels
    u = np.round(points[:, 0] / points[:, 2] * frame.K[0, 0] + frame.K[0, 2]).astype(int)
    v = np.round(points[:, 1] / points[:, 2] * frame.K[1, 1] + frame.K[1, 2]).astype(int)
    assert np.mean(seg.labels[v, u] == labels) > 0.99


def test_read_ply_layout(tmp_path):
    dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("red", "u1"), ("green", "u1"),
                      ("blue", "u1"), ("label", "<i4")])  # fmt: skip
    vertices = np.zeros(3, dtype)
    vertices["z"] = [0.5, 0.6, 0.7]
    vertices["label"] = [1, 2, 2]
    header = (
        "ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\n"
        "property float y\nproperty float z\nproperty uchar red\nproperty uchar green\n"
        "property uchar blue\nproperty int label\nend_header\n"
    )
    path = tmp_path / "cloud.ply"
    path.write_bytes(header.encode() + vertices.tobytes())
    read = read_ply(path)
    assert np.allclose(read["z"], [0.5, 0.6, 0.7]) and read["label"].tolist() == [1, 2, 2]
    path.write_bytes(header.replace("binary_little_endian", "ascii").encode())
    with pytest.raises(ValueError, match="little-endian"):
        read_ply(path)


def test_frame_and_segmentation_checks():
    with pytest.raises(ValueError, match="don't match"):
        Frame(np.zeros((4, 5, 3)), np.zeros((4, 6)), np.eye(3))
    frame = Frame(np.zeros((4, 5, 3)), np.full((4, 5), np.nan), np.eye(3))
    assert not frame.depth.any() and frame.intrinsics == [1, 1, 0, 0, 5, 4]
    labels = np.zeros((4, 5), np.uint16)
    labels[1, 1:3] = 2
    seg = Segmentation(labels, [[0, 0, 1], [0, 0, 1]], [2, 2])
    assert seg.label_ids == [2] and seg.mask(2).sum() == 2 and len(seg.points(2)) == 2
    with pytest.raises(ValueError):
        Segmentation(labels, [[0, 0, 1]], [2, 2])
