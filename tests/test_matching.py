"""Matching segments to CAD models on synthetic scenes (CPU: a smaller problem than the default)."""

from __future__ import annotations

import numpy as np
import pytest
import trimesh

from ll4ma_pose_estimation.config import MatchingConfig
from ll4ma_pose_estimation.frames import Frame, Segmentation
from ll4ma_pose_estimation.matching import CadMatcher, rotation_group
from synthetic import lie_flat, logs, render

SMALL = MatchingConfig(segment_points=150, model_points=400, icp_iterations=20)


@pytest.fixture(scope="module")
def library():
    return logs()


@pytest.fixture(scope="module")
def scene(library):
    names = ["log_2", "log_4", "log_1", "log_3"]
    poses = [
        lie_flat(-0.08, -0.05, 0.3, 0.009),
        lie_flat(0.05, 0.06, -0.8, 0.009),
        lie_flat(0.09, -0.08, 1.2, 0.009),
        lie_flat(-0.06, 0.12, 0.1, 0.0087, roll=np.pi / 2),  # on its side
    ]
    frame, seg = render([library[n].mesh for n in names], poses)
    return names, poses, frame, seg


def test_rotation_group():
    group = rotation_group()
    assert group.shape == (24, 3, 3)
    assert np.allclose(np.linalg.det(group), 1)
    assert len({tuple(R.round().astype(int).ravel()) for R in group}) == 24


def _check(match, name, true_pose, library, tolerance=0.005):
    """Right model, center within `tolerance`, long axis within 5 degrees (a log's roll about its
    long axis is hard to see from above: FoundationPose settles it)."""
    assert match.accepted and match.name == name, match
    obj = library[name]
    error = np.linalg.norm(obj.center_in_camera(match.pose) - obj.center_in_camera(true_pose))
    assert error < tolerance
    cos = abs(match.pose[:3, 0] @ true_pose[:3, 0])
    assert np.degrees(np.arccos(min(cos, 1.0))) < 5


def test_matches_each_log(library, scene):
    names, poses, frame, seg = scene
    matches = {m.label: m for m in CadMatcher(library, SMALL, "cpu").match(frame, seg)}
    assert sorted(matches) == [1, 2, 3, 4]
    for label, (name, pose) in enumerate(zip(names, poses, strict=True), start=1):
        # Fewer model points than the default: samples ~5 mm apart along the log.
        _check(matches[label], name, pose, library, tolerance=0.008)
        # The right model beats every other by a margin.
        others = [s for n, s in matches[label].scores.items() if n != name]
        assert all(s < matches[label].score - 0.15 for s in others)


def test_too_long_models_are_not_tried(library, scene):
    _, _, frame, seg = scene
    matches = {m.label: m for m in CadMatcher(library, SMALL, "cpu").match(frame, seg)}
    assert set(matches[2].scores) == {"log_4"}  # log_4's segment: only log_4 is long enough


def test_unknown_shapes_are_rejected(library):
    shapes = [trimesh.creation.icosphere(subdivisions=3, radius=0.03),
              trimesh.creation.box(extents=(0.05, 0.05, 0.05))]  # fmt: skip
    poses = [lie_flat(-0.07, 0.0, 0.0, 0.03), lie_flat(0.08, 0.02, 0.4, 0.025)]
    frame, seg = render(shapes, poses)
    matches = CadMatcher(library, SMALL, "cpu").match(frame, seg)
    assert matches and not any(m.accepted for m in matches), matches


def test_small_segments_are_skipped(library, scene):
    _, _, frame, seg = scene
    config = MatchingConfig(**{**SMALL.__dict__, "min_segment_points": 100_000})
    assert CadMatcher(library, config, "cpu").match(frame, seg) == []


def test_segments_cut_by_the_image_edge_are_skipped(library):
    # A 2-notch log half out of view (the image cropped at its center): what shows fits a 1-notch.
    frame, seg = render([library["log_2"].mesh], [lie_flat(0.0, 0.0, 0.0, 0.009)])
    cut = int(frame.K[0, 2])
    p = seg.cloud_points
    keep = frame.K[0, 0] * p[:, 0] / p[:, 2] + frame.K[0, 2] < cut
    frame = Frame(frame.rgb[:, :cut], frame.depth[:, :cut], frame.K)
    seg = Segmentation(seg.labels[:, :cut], p[keep], seg.cloud_labels[keep])
    assert CadMatcher(library, SMALL, "cpu").match(frame, seg) == []
    keep_cut = MatchingConfig(**{**SMALL.__dict__, "border_px": 0})
    matches = CadMatcher(library, keep_cut, "cpu").match(frame, seg)
    assert [m.name for m in matches if m.accepted] == ["log_1"]  # what the rule prevents


@pytest.mark.gpu
def test_default_config_on_the_gpu(library, scene):
    names, poses, frame, seg = scene
    matches = {m.label: m for m in CadMatcher(library, MatchingConfig(), "cuda").match(frame, seg)}
    for label, (name, pose) in enumerate(zip(names, poses, strict=True), start=1):
        _check(matches[label], name, pose, library)
