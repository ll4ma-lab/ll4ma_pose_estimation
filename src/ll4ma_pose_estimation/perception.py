"""Live segmentation by ll4ma_perception, in its own process and venv.

ll4ma_perception and FoundationPose can't share an environment (numpy < 2 against numpy 2, and
FoundationPose changes global torch state), so :class:`PerceptionClient` runs
``perception_worker.py`` under ll4ma_perception's Python and sends it frames through files.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import threading
import time
from pathlib import Path

import numpy as np

from .frames import Frame, Segmentation

WORKER = Path(__file__).with_name("perception_worker.py")
ENV_VAR = "LL4MA_PERCEPTION_PYTHON"


class PerceptionUnavailable(RuntimeError):
    """ll4ma_perception's Python or worker isn't there."""


def find_python(python: str | Path | None = None) -> Path:
    """ll4ma_perception's Python: ``python``, else $LL4MA_PERCEPTION_PYTHON, else its venv
    beside this checkout (``../ll4ma_perception/.venv/bin/python``)."""
    for given in (python, os.environ.get(ENV_VAR)):
        if given:
            path = Path(given).expanduser()
            if not path.exists():
                raise PerceptionUnavailable(f"ll4ma_perception's Python {path} doesn't exist")
            return path
    stack = Path(__file__).resolve().parents[3]
    path = stack / "ll4ma_perception" / ".venv" / "bin" / "python"
    if not path.exists():
        raise PerceptionUnavailable(
            f"no ll4ma_perception venv at {path}: run `uv sync` in {path.parents[2]}, or give its "
            f"Python with --perception-python or ${ENV_VAR}"
        )
    return path


class PerceptionClient:
    """ll4ma_perception's pipeline in a worker process: ``segment(frame) -> Segmentation``.

    ``config``: an ll4ma_perception pipeline YAML (None: its defaults). The worker's messages
    (model loading, weight downloads, errors) go to this process's stderr.
    """

    def __init__(
        self,
        python: str | Path | None = None,
        config: str | Path | None = None,
        env: dict[str, str] | None = None,
    ) -> None:
        self.python = find_python(python)
        self._lock = threading.Lock()
        self._dir = Path(tempfile.mkdtemp(
            prefix="ll4ma_pose_", dir="/dev/shm" if os.path.isdir("/dev/shm") else None
        ))  # fmt: skip
        try:
            self.process = subprocess.Popen(
                [str(self.python), str(WORKER)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
                bufsize=1,
                env={**os.environ, **env} if env else None,
            )
        except OSError as exc:
            raise PerceptionUnavailable(f"can't start {self.python}: {exc}") from exc
        try:
            reply = self._request({"op": "init", "config": str(config) if config else None})
        except RuntimeError as exc:
            self.close()
            raise PerceptionUnavailable(f"ll4ma_perception didn't start: {exc}") from exc
        self.version = reply.get("version")
        self.last_seconds: float | None = None

    @property
    def alive(self) -> bool:
        return self.process.poll() is None

    def segment(self, frame: Frame) -> Segmentation:
        with self._lock:
            stamp = f"{os.getpid()}_{time.monotonic_ns()}"
            frames, out = self._dir / f"frames_{stamp}.npz", self._dir / f"out_{stamp}.npz"
            try:
                np.savez(
                    frames,
                    rgb=frame.rgb,
                    depth=frame.depth,
                    intrinsics=np.asarray(frame.intrinsics, dtype=np.float64),
                )
                reply = self._request({"op": "segment", "frames": str(frames), "out": str(out)})
                with np.load(out) as data:
                    segmentation = Segmentation(
                        data["labels"], data["cloud_points"], data["cloud_labels"]
                    )
            finally:
                frames.unlink(missing_ok=True)
                out.unlink(missing_ok=True)
            self.last_seconds = reply.get("seconds")
            return segmentation

    def _request(self, message: dict) -> dict:
        if not self.alive:
            raise PerceptionUnavailable("ll4ma_perception's worker exited (see its messages above)")
        self.process.stdin.write(json.dumps(message) + "\n")
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise PerceptionUnavailable("ll4ma_perception's worker exited (see its messages above)")
        reply = json.loads(line)
        if not reply.get("ok"):
            raise RuntimeError(reply.get("error", "ll4ma_perception failed"))
        return reply

    def close(self) -> None:
        if self.alive:
            try:
                self.process.stdin.write(json.dumps({"op": "quit"}) + "\n")
                self.process.stdin.flush()
                self.process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired):
                self.process.kill()
        for path in self._dir.glob("*"):
            path.unlink(missing_ok=True)
        self._dir.rmdir()

    def __enter__(self) -> PerceptionClient:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class BackgroundSegmenter:
    """Segments one frame at a time on a thread while the caller keeps tracking.

    ``submit(frame, context)`` starts one if none is running; ``poll()`` returns
    ``(frame, context, segmentation)`` once, when it's done (and raises its error if it failed).
    """

    def __init__(self, client: PerceptionClient) -> None:
        self.client = client
        self._thread: threading.Thread | None = None
        self._result: tuple | None = None
        self._error: BaseException | None = None
        self.started_at: float | None = None

    @property
    def busy(self) -> bool:
        return self._thread is not None

    def submit(self, frame: Frame, context=None) -> bool:
        if self.busy:
            return False
        self.started_at = time.perf_counter()

        def run() -> None:
            try:
                self._result = (frame, context, self.client.segment(frame))
            except BaseException as exc:  # handed to the caller in poll()
                self._error = exc

        self._thread = threading.Thread(target=run, name="ll4ma_perception", daemon=True)
        self._thread.start()
        return True

    def poll(self) -> tuple | None:
        if self._thread is None or self._thread.is_alive():
            return None
        self._thread.join()
        self._thread = None
        result, error = self._result, self._error
        self._result, self._error = None, None
        if error is not None:
            raise error
        return result
