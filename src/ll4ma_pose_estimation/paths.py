"""Where downloaded models (DINOv2) and compiled CUDA kernels go."""

from __future__ import annotations

import os
from pathlib import Path

CACHE_ENV = "LL4MA_POSE_CACHE"


def _checkout_root() -> Path | None:
    """The repo root when running from a source checkout (src layout, editable install)."""
    root = Path(__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").is_file() else None


def cache_dir() -> Path:
    """``$LL4MA_POSE_CACHE``, else ``<repo>/weights`` (gitignored) in a source checkout, else
    ``~/.cache/ll4ma_pose_estimation`` for a non-editable install."""
    if env := os.environ.get(CACHE_ENV):
        return Path(env)
    root = _checkout_root()
    return root / "weights" if root else Path.home() / ".cache" / "ll4ma_pose_estimation"


def huggingface_cache() -> Path:
    return cache_dir() / "huggingface"
