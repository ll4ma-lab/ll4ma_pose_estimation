"""ll4ma_perception's side of the live link: runs under ll4ma_perception's own venv's Python.

:class:`ll4ma_pose_estimation.perception.PerceptionClient` starts it. It imports only the standard
library, numpy and ll4ma_perception (never this package). Pixels go through files, not the pipe.

Protocol: one JSON object per line on stdin, one reply per line on stdout.
    {"op": "init", "config": YAML path or null}          -> {"ok": true, "version": str}
    {"op": "segment", "frames": path, "out": path}
        frames .npz: "rgb" (H, W, 3) uint8, "depth" (H, W) float32 m (0: none),
                     "intrinsics" [fx, fy, cx, cy, width, height]
        out .npz:    "labels" (H, W) uint16 (0 the background, 1..K the segments),
                     "cloud_points" (N, 3) float32 m, "cloud_labels" (N,) int32
                                                      -> {"ok": true, "objects": K, "seconds": s}
    {"op": "quit"}
A failed request replies {"ok": false, "error": "..."} and the worker keeps going.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback

# Run as a script, this file's folder (this package's modules) comes first on sys.path: drop it,
# so nothing here shadows a module of ll4ma_perception's env.
if sys.path and sys.path[0] and os.path.abspath(__file__).startswith(os.path.abspath(sys.path[0])):
    sys.path.pop(0)

import numpy as np  # noqa: E402


class Segmenter:
    def __init__(self, config: str | None) -> None:
        import ll4ma_perception
        from ll4ma_perception import PerceptionPipeline

        self.version = getattr(ll4ma_perception, "__version__", "unknown")
        self.pipeline = PerceptionPipeline.from_config(config)

    def segment(self, msg: dict) -> dict:
        from ll4ma_perception import CameraIntrinsics

        with np.load(msg["frames"]) as frames:
            rgb, depth = frames["rgb"], frames["depth"]
            fx, fy, cx, cy, width, height = frames["intrinsics"].tolist()
        intrinsics = CameraIntrinsics(fx, fy, cx, cy, int(width), int(height))
        start = time.perf_counter()
        result = self.pipeline.segment_rgbd(rgb, depth, intrinsics)
        seconds = time.perf_counter() - start
        labels = np.asarray(result.label_image, dtype=np.uint16)
        np.savez(
            msg["out"],
            labels=labels,
            cloud_points=np.asarray(result.pointcloud.points, dtype=np.float32),
            cloud_labels=np.asarray(result.pointcloud.labels, dtype=np.int32),
        )
        return {"objects": int(len(np.unique(labels[labels > 0]))), "seconds": seconds}


def main() -> None:
    protocol = os.fdopen(os.dup(1), "w", buffering=1)  # models may print: keep stdout for replies
    sys.stdout = sys.stderr
    segmenter = None
    for line in sys.stdin:
        msg = json.loads(line)
        op = msg.get("op")
        if op == "quit":
            break
        try:
            if op == "init":
                segmenter = Segmenter(msg.get("config"))
                reply = {"version": segmenter.version}
            elif op == "segment":
                if segmenter is None:
                    raise RuntimeError("segment before init")
                reply = segmenter.segment(msg)
            else:
                raise RuntimeError(f"unknown op {op!r}")
            protocol.write(json.dumps({"ok": True, **reply}) + "\n")
        except Exception as exc:  # report it and keep serving
            traceback.print_exc()
            protocol.write(
                json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n"
            )
        protocol.flush()


if __name__ == "__main__":
    main()
