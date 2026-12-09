"""The tracker's bookkeeping with a stand-in for FoundationPose (CPU)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from ll4ma_pose_estimation.config import MatchingConfig, PoseConfig, TrackingConfig
from ll4ma_pose_estimation.foundationpose import PreparedFrame
from ll4ma_pose_estimation.frames import Frame
from ll4ma_pose_estimation.matching import CadMatcher
from ll4ma_pose_estimation.structures import ObjectPose
from ll4ma_pose_estimation.tracker import MultiObjectTracker, Track, depth_support
from synthetic import TABLE_DEPTH, H, K, W, lie_flat, logs, render


def test_depth_support():
    observed = torch.tensor([[0.50, 0.50, 0.60, 0.40, 0.0]])
    rendered = torch.tensor([[[0.50, 0.505, 0.50, 0.50, 0.50]], [[0.0, 0.0, 0.0, 0.0, 0.0]]])
    support, contradict, drawn, supported = depth_support(observed, rendered, 0.01)
    # 0.50 and 0.505 agree, 0.60 is behind (contradicts), 0.40 is in front (ignored), 0: no data.
    assert support.tolist() == [2, 0] and contradict.tolist() == [1, 0] and drawn.tolist() == [5, 0]
    assert supported[0, 0].tolist() == [True, True, False, False, False]


class FakeRunner:
    """FoundationPose's stand-in: refining keeps the poses; rendering is the object's footprint
    from the synthetic renderer, at its depth."""

    def __init__(self, library):
        self.library = library
        self.refined = []

    def refine(self, name, prepared, poses, iterations=None):
        self.refined.append((name, len(poses)))
        return np.asarray(poses, dtype=float)

    def render_depth(self, name, poses, K_, height, width):
        out = []
        for pose in poses:
            frame, _ = render([self.library[name].mesh], [pose], noise=0, table=False)
            out.append(frame.depth)
        return torch.as_tensor(np.stack(out))


class FakeEstimator:
    """Matching for real (CPU), FoundationPose's pose = the match's."""

    def __init__(self, library):
        self.library = library
        self.config = PoseConfig(obj_rep="cad")
        self.runner = FakeRunner(library)
        small = MatchingConfig(segment_points=150, model_points=400, icp_iterations=20)
        self.matcher = CadMatcher(library, small, "cpu")
        self.posed = []

    def match(self, frame, segmentation):
        return self.matcher.match(frame, segmentation)

    def pose(self, frame, segmentation, matches):
        self.posed.extend(m.label for m in matches)
        return [ObjectPose(m.name, m.pose, m.label, m.score, 1.0) for m in matches]


def _prepared(frame: Frame) -> PreparedFrame:
    return PreparedFrame(frame, torch.as_tensor(frame.depth), None)


@pytest.fixture(scope="module")
def library():
    return logs()


def test_adds_tracks_then_skips_what_they_explain(library):
    estimator = FakeEstimator(library)
    tracker = MultiObjectTracker(estimator, TrackingConfig())
    poses = [lie_flat(-0.06, -0.04, 0.3, 0.009), lie_flat(0.06, 0.05, -0.5, 0.009)]
    frame, seg = render([library["log_2"].mesh, library["log_3"].mesh], poses)
    new, dropped = tracker.add(frame, seg)
    assert sorted(t.name for t in new) == ["log_2", "log_3"] and [t.id for t in new] == [1, 2]
    assert dropped == []
    assert tracker.step(_prepared(frame)) == []
    assert all(t.support > 0.9 and t.visible > 0.9 for t in tracker.tracks)

    # A third log appears; segmenting this frame again adds only it.
    poses.append(lie_flat(0.0, 0.13, 1.4, 0.009))
    frame, seg = render([library[n].mesh for n in ("log_2", "log_3", "log_1")], poses)
    evidence = tracker.evidence()
    estimator.posed.clear()
    new, dropped = tracker.add(frame, seg, evidence)
    assert [t.name for t in new] == ["log_1"] and estimator.posed == [3]
    assert len(tracker.tracks) == 3 and dropped == []
    assert all(t.unconfirmed == 0 for t in tracker.tracks)


def test_drops_a_track_the_segmentation_stops_confirming(library):
    # The object was taken away and the pose sank into the table, where depth agrees with it:
    # only the segmentation (no segment there) tells.
    estimator = FakeEstimator(library)
    tracker = MultiObjectTracker(estimator, TrackingConfig(unconfirmed_after=2))
    frame, seg = render([library["log_2"].mesh], [lie_flat(0.0, 0.0, 0.2, 0.009)])
    tracker.add(frame, seg)
    sunk = lie_flat(0.0, 0.0, 0.2, -0.009)  # the top at the table's depth
    tracker.tracks[0].pose = sunk
    empty, empty_seg = render([], [])
    tracker.step(_prepared(empty))
    assert tracker.tracks[0].support > 0.9  # depth can't tell
    _, dropped = tracker.add(empty, empty_seg, tracker.evidence())
    assert dropped == [] and tracker.tracks[0].unconfirmed == 1
    tracker.step(_prepared(empty))
    _, dropped = tracker.add(empty, empty_seg, tracker.evidence())
    assert [t.name for t in dropped] == ["log_2"] and tracker.tracks == []


def test_drops_a_track_that_lost_its_object(library):
    estimator = FakeEstimator(library)
    config = TrackingConfig(lost_after=3)
    tracker = MultiObjectTracker(estimator, config)
    pose = lie_flat(0.0, 0.0, 0.2, 0.009)
    frame, seg = render([library["log_2"].mesh], [pose])
    tracker.add(frame, seg)
    # The log is gone: the table is where the log's top was, 1.8 cm farther.
    empty = Frame(frame.rgb, np.full((H, W), TABLE_DEPTH, np.float32), K)
    for i in range(config.lost_after - 1):
        assert tracker.step(_prepared(empty)) == []
        assert tracker.tracks[0].misses == i + 1 and tracker.tracks[0].support < 0.3
    assert [t.name for t in tracker.step(_prepared(empty))] == ["log_2"]
    assert tracker.tracks == []


def test_keeps_a_track_behind_a_hand(library):
    estimator = FakeEstimator(library)
    tracker = MultiObjectTracker(estimator, TrackingConfig(lost_after=2))
    pose = lie_flat(0.0, 0.0, 0.2, 0.009)
    frame, seg = render([library["log_2"].mesh], [pose])
    tracker.add(frame, seg)
    depth = frame.depth.copy()
    depth[:, : W // 2 + 10] = 0.3  # a hand over half of it, nearer: says nothing
    for _ in range(5):
        assert tracker.step(_prepared(Frame(frame.rgb, depth, K))) == []
    assert tracker.tracks[0].support > 0.9 and tracker.tracks[0].visible < 0.9


def test_drops_the_less_supported_duplicate(library):
    estimator = FakeEstimator(library)
    tracker = MultiObjectTracker(estimator, TrackingConfig())
    pose = lie_flat(0.0, 0.0, 0.2, 0.009)
    beside = lie_flat(0.0, 0.018, 0.2, 0.009)  # a log 1.8 cm over: not the same pixels
    near = pose.copy()
    near[:3, 3] += [0.003, 0.002, 0]
    tracks = [Track(1, "log_2", pose), Track(2, "log_2", beside), Track(3, "log_2", near),
              Track(4, "log_3", pose)]  # fmt: skip
    tracker.tracks = list(tracks)
    frame, _ = render([library["log_2"].mesh], [pose])
    dropped = tracker.step(_prepared(frame))
    # 3 (a little off) and 4 (the wrong model, overhanging the log) explain the log's pixels
    # less well than 1.
    assert sorted(t.id for t in dropped) == [3, 4]
    assert [t.id for t in tracker.tracks] == [1, 2]
    assert sorted(estimator.runner.refined) == [("log_2", 3), ("log_3", 1)]  # a batch per model
