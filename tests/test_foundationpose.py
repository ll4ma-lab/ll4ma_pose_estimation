"""End to end with FoundationPose on synthetic RGB-D (needs a GPU and FoundationPose's weights)."""

from __future__ import annotations

import numpy as np
import pytest

from ll4ma_pose_estimation.config import FoundationPoseConfig, PoseConfig
from ll4ma_pose_estimation.tracker import MultiObjectTracker
from synthetic import lie_flat, logs, render

pytestmark = [pytest.mark.gpu, pytest.mark.foundationpose]

# The CAD logs. FoundationPose gets a long log's roll (about its axis) 15 to 30 degrees wrong: the
# crop spans the whole log, so the notches, all that shows the roll of a near-round log, are a few
# pixels.
NAMES = ["log_1", "log_2"]
CAD = PoseConfig(obj_rep="cad")  # the synthetic logs have no reference views


@pytest.fixture(scope="module")
def library():
    return logs()


@pytest.fixture(scope="module")
def estimator(library):
    from ll4ma_pose_estimation.estimator import PoseEstimator

    return PoseEstimator(library, CAD)


def _poses(dx=0.0, dyaw=0.0):
    return [lie_flat(-0.05 + dx, -0.04, 0.4 + dyaw, 0.009), lie_flat(0.05 + dx, 0.06, -0.6, 0.009)]


def _errors(pose, true_pose, obj):
    """Center error (m) and rotation error (degrees), the closest symmetric twin."""
    center = np.linalg.norm(obj.center_in_camera(pose) - obj.center_in_camera(true_pose))
    angles = []
    for tf in obj.symmetry_tfs:
        R = (true_pose @ tf)[:3, :3].T @ pose[:3, :3]
        angles.append(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))
    return center, min(angles)


def _check(poses, true_poses, library, center_tol=0.005, angle_tol=8.0):
    by_name = {p.name: p for p in poses}
    assert sorted(by_name) == sorted(NAMES)
    for name, true_pose in zip(NAMES, true_poses, strict=True):
        center, angle = _errors(by_name[name].pose, true_pose, library[name])
        assert center < center_tol and angle < angle_tol, (name, center, angle)


@pytest.mark.parametrize("mode", ["register", "refine"])
def test_estimate(estimator, library, mode):
    true_poses = _poses()
    frame, seg = render([library[n].mesh for n in NAMES], true_poses)
    estimator.config = CAD.replace(foundationpose=FoundationPoseConfig(mode=mode))
    try:
        poses = estimator.estimate(frame, seg)
    finally:
        estimator.config = CAD
    _check(poses, true_poses, library)
    assert all((p.fp_score is not None) == (mode == "register") for p in poses)


def test_track(estimator, library):
    tracker = MultiObjectTracker(estimator)
    true_poses = _poses()
    frame, seg = render([library[n].mesh for n in NAMES], true_poses)
    tracker.add(frame, seg)
    for step in range(1, 6):  # 4 mm and 2 degrees a frame
        true_poses = _poses(dx=0.004 * step, dyaw=np.radians(2) * step)
        frame, _ = render([library[n].mesh for n in NAMES], true_poses, seed=step)
        assert tracker.step(estimator.runner.prepare(frame)) == []
    _check(tracker.poses(), true_poses, library)
    assert all(t.support > 0.8 for t in tracker.tracks)

    # Both logs are taken away: the tracks are dropped, by depth or, for a pose that sank into
    # the table, by the segmentations that no longer have it.
    empty, empty_seg = render([], [])
    dropped = []
    for i in range(1, 3 * tracker.config.redetect_every):
        dropped += tracker.step(estimator.runner.prepare(empty))
        if i % tracker.config.redetect_every == 0:
            dropped += tracker.add(empty, empty_seg, tracker.evidence())[1]
    assert sorted(t.name for t in dropped) == sorted(NAMES) and tracker.tracks == []
