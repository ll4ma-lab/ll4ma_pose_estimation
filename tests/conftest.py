"""Markers: ``gpu`` tests are skipped without CUDA; ``foundationpose`` tests also need
FoundationPose importable with its weights; ``slow`` tests (minutes) run only with
``--run-slow``."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))  # the tests' helpers (synthetic.py)


def _cuda_available() -> bool:
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available()


def _foundationpose_missing() -> str | None:
    try:
        import importlib.util

        spec = importlib.util.find_spec("estimater")
    except ImportError:
        spec = None
    if spec is None or spec.origin is None:
        return "FoundationPose isn't installed"
    weights = Path(spec.origin).parent / "weights"
    runs = ("2023-10-28-18-33-37", "2024-01-11-20-02-45")
    if not all((weights / run / "model_best.pth").exists() for run in runs):
        return f"FoundationPose's weights aren't in {weights}"
    return None


def pytest_addoption(parser):
    parser.addoption("--run-slow", action="store_true", help="also run the slow tests")


def pytest_collection_modifyitems(config, items):
    # FoundationPose changes global torch state when imported: run its tests after the others.
    items.sort(key=lambda item: "foundationpose" in item.keywords)
    cuda = _cuda_available()
    fp_missing = _foundationpose_missing() if cuda else None
    for item in items:
        if "slow" in item.keywords and not config.getoption("--run-slow"):
            item.add_marker(pytest.mark.skip(reason="slow: pytest --run-slow"))
        elif not cuda and ("gpu" in item.keywords or "foundationpose" in item.keywords):
            item.add_marker(pytest.mark.skip(reason="needs a CUDA GPU"))
        elif fp_missing and "foundationpose" in item.keywords:
            item.add_marker(pytest.mark.skip(reason=fp_missing))
