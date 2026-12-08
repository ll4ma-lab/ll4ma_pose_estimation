"""A RealSense's color and its depth aligned to it, as :class:`~ll4ma_pose_estimation.Frame`."""

from __future__ import annotations

import numpy as np

from .frames import Frame


class RealSense:
    """The first RealSense (or the one with ``serial``): color, and sensor depth aligned to it."""

    def __init__(
        self, width: int = 1280, height: int = 720, fps: int = 30, serial: str | None = None
    ) -> None:
        try:
            import pyrealsense2 as rs
        except ImportError:
            raise SystemExit("pyrealsense2 is missing: uv sync --extra realsense") from None
        self._rs = rs
        self.pipeline = rs.pipeline()
        config = rs.config()
        if serial:
            config.enable_device(serial)
        config.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        config.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        profile = self.pipeline.start(config)
        device = profile.get_device()
        self.name = (
            f"{device.get_info(rs.camera_info.name)} "
            f"{device.get_info(rs.camera_info.serial_number)}"
        )
        self.depth_scale = device.first_depth_sensor().get_depth_scale()
        self.align = rs.align(rs.stream.color)
        i = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
        self.K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]], dtype=float)
        for _ in range(30):  # let auto exposure settle
            self.pipeline.wait_for_frames()

    def read(self) -> Frame:
        frames = self.align.process(self.pipeline.wait_for_frames())
        rgb = np.asanyarray(frames.get_color_frame().get_data()).copy()
        depth = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32)
        return Frame(rgb, depth * self.depth_scale, self.K)

    def stop(self) -> None:
        self.pipeline.stop()

    def __enter__(self) -> RealSense:
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
