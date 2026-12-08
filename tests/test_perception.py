"""The worker protocol, with a stand-in ll4ma_perception package (no models, no GPU)."""

from __future__ import annotations

import sys
import textwrap

import numpy as np
import pytest

from ll4ma_pose_estimation import Frame
from ll4ma_pose_estimation.perception import (
    ENV_VAR,
    BackgroundSegmenter,
    PerceptionClient,
    PerceptionUnavailable,
    find_python,
)

FAKE = """
import numpy as np

__version__ = "fake"


class CameraIntrinsics:
    def __init__(self, fx, fy, cx, cy, width, height):
        self.fx, self.width, self.height = fx, width, height


class _Cloud:
    def __init__(self, points, labels):
        self.points, self.labels = points, labels


class _Result:
    def __init__(self, labels, cloud):
        self.label_image, self.pointcloud = labels, cloud


class PerceptionPipeline:
    def __init__(self, config):
        self.config = config

    @classmethod
    def from_config(cls, config):
        if config == "bad.yaml":
            raise FileNotFoundError(config)
        return cls(config)

    def segment_rgbd(self, rgb, depth, intrinsics):
        if intrinsics.fx < 0:
            raise ValueError("negative focal length")
        labels = np.zeros(depth.shape, np.uint16)
        labels[depth > 0.5] = 1
        v, u = np.nonzero(labels)
        points = np.stack([u, v, depth[v, u]], axis=1).astype(np.float32)
        return _Result(labels, _Cloud(points, labels[v, u].astype(np.int32)))
"""


@pytest.fixture
def fake_env(tmp_path):
    package = tmp_path / "ll4ma_perception"
    package.mkdir()
    (package / "__init__.py").write_text(textwrap.dedent(FAKE))
    return {"PYTHONPATH": str(tmp_path)}


def _frame(fx=100.0):
    depth = np.zeros((6, 8), np.float32)
    depth[2:4, 3:6] = 0.8
    return Frame(np.zeros((6, 8, 3), np.uint8), depth, [[fx, 0, 4], [0, 100, 3], [0, 0, 1]])


def test_segment_through_the_worker(fake_env):
    with PerceptionClient(sys.executable, env=fake_env) as client:
        assert client.version == "fake"
        seg = client.segment(_frame())
        assert seg.label_ids == [1] and seg.mask(1).sum() == 6
        assert np.allclose(seg.points(1)[:, 2], 0.8)
        assert isinstance(client.last_seconds, float)
        # A failed request is reported, and the worker keeps serving.
        with pytest.raises(RuntimeError, match="negative focal length"):
            client.segment(_frame(fx=-1.0))
        assert client.segment(_frame()).label_ids == [1]
        files = list(client._dir.iterdir())
    assert files == []
    assert not client.alive


def test_background_segmenter(fake_env):
    with PerceptionClient(sys.executable, env=fake_env) as client:
        background = BackgroundSegmenter(client)
        assert background.poll() is None
        assert background.submit(_frame(), context="t0")
        assert not background.submit(_frame())  # one at a time
        while (done := background.poll()) is None:
            pass
        frame, context, seg = done
        assert context == "t0" and seg.label_ids == [1] and not background.busy
        background.submit(_frame(fx=-1.0))
        while background.busy:
            try:
                background.poll()
            except RuntimeError as exc:
                assert "negative focal length" in str(exc)
                break


def test_bad_config_and_missing_python(fake_env, tmp_path, monkeypatch):
    with pytest.raises(PerceptionUnavailable, match="didn't start"):
        PerceptionClient(sys.executable, config="bad.yaml", env=fake_env)
    with pytest.raises(PerceptionUnavailable, match="doesn't exist"):
        find_python(tmp_path / "nope" / "python")
    monkeypatch.setenv(ENV_VAR, sys.executable)
    assert str(find_python()) == sys.executable
