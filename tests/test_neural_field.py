"""Rebuilding a mesh from views with known poses: FoundationPose's neural object field (slow:
pytest --run-slow; needs the rebuild extra)."""

from __future__ import annotations

import importlib.util

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from synthetic import K, logs, render

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.slow,
    pytest.mark.skipif(
        importlib.util.find_spec("kaolin") is None, reason="needs the rebuild extra (kaolin)"
    ),  # fmt: skip
]


def test_rebuild_a_log_from_16_views(tmp_path):
    from ll4ma_pose_estimation.cli import surface_distances
    from ll4ma_pose_estimation.neural_field import rebuild

    log = logs()["log_2"]
    rng = np.random.default_rng(0)
    rgbs, depths, masks, cam_in_obs = [], [], [], []
    for i in range(16):
        pose = np.eye(4)
        pose[:3, :3] = Rotation.random(random_state=i).as_matrix()
        pose[:3, 3] = [rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05), 0.5]
        pose[:3, 3] -= pose[:3, :3] @ log.center
        frame, seg = render([log.mesh], [pose], table=False, seed=i)
        rgbs.append(frame.rgb)
        depths.append(frame.depth)
        masks.append(seg.labels == 1)
        cam_in_obs.append(np.linalg.inv(pose))
    mesh = rebuild(np.stack(rgbs), np.stack(depths), np.stack(masks), np.stack(cam_in_obs), K,
                   tmp_path / "field")  # fmt: skip
    assert np.allclose(np.sort(mesh.extents), np.sort(log.mesh.extents), atol=0.003)
    there, back = surface_distances(mesh, log.mesh)
    assert there.mean() < 0.0015 and back.mean() < 0.0015, (there.mean(), back.mean())
    assert mesh.visual.kind == "texture"
