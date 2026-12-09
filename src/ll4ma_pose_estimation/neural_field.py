"""A textured mesh of an object from its reference views: FoundationPose's neural object field.

FoundationPose's model-free mode rebuilds each object from RGB-D reference views whose object poses
are known (its ``bundlesdf/run_nerf.py``, after BundleSDF), then uses the mesh as it would a CAD
model. This runs that code from the fork, unchanged:

* Its CUDA kernels (``bundlesdf/mycuda``: ``common`` and ``gridencoder``) are compiled here, once,
  with torch's JIT extension builder, from a copy of their sources updated for torch 2.x (C++17,
  and ``AT_DISPATCH_*`` on ``scalar_type()``), and put where the fork's flat imports look for
  them. It also needs kaolin (the ``rebuild`` extra). Its texturing gets back
  ``Trimesh.remove_duplicate_faces``, which trimesh 4 removed.
* Its scene-bounds step downsamples at a fixed 1 cm and its config is in meters, sized for objects
  of ~10 cm and more. So the views are scaled up first, depth and poses alike (the images don't
  change), to make the object ``field_diameter`` across, and the mesh is scaled back.

Run it in its own process (``ll4ma-pose build-refs``): it imports FoundationPose's ``Utils``.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import yaml

CACHE = Path(os.environ.get("LL4MA_POSE_CACHE", Path.home() / ".cache" / "ll4ma_pose_estimation"))

_EIGEN = ("/usr/include/eigen3", "/usr/local/include/eigen3")
_CUDA_FLAGS = ["-O3", "-std=c++17", "-U__CUDA_NO_HALF_OPERATORS__",
               "-U__CUDA_NO_HALF_CONVERSIONS__", "-U__CUDA_NO_HALF2_OPERATORS__"]  # fmt: skip
_run_nerf = None


def foundationpose_root() -> Path:
    """The FoundationPose checkout this env uses (it's installed editable)."""
    spec = importlib.util.find_spec("estimater")
    if spec is None or spec.origin is None:
        raise ImportError("FoundationPose isn't installed in this env")
    return Path(spec.origin).parent


def load_bundlesdf():
    """FoundationPose's ``bundlesdf/run_nerf.py``, with its CUDA kernels built and in place."""
    global _run_nerf
    if _run_nerf is not None:
        return _run_nerf
    import kaolin  # noqa: F401 - fail early: the neural field's octree needs it
    from torch.utils.cpp_extension import load

    root = foundationpose_root()
    build = CACHE / "mycuda"
    src = _patched_sources(root / "bundlesdf" / "mycuda", build / "src")
    eigen = [d for d in _EIGEN if os.path.isdir(d)]
    if not eigen:
        raise RuntimeError("Eigen 3 headers not found: sudo apt install libeigen3-dev")
    kwargs: dict[str, Any] = dict(
        extra_cflags=["-O3", "-std=c++17"], extra_cuda_cflags=_CUDA_FLAGS,
        extra_include_paths=eigen, verbose=False,
    )  # fmt: skip
    (build / "common").mkdir(parents=True, exist_ok=True)
    (build / "gridencoder").mkdir(parents=True, exist_ok=True)
    common = load("fp_bundlesdf_common", [str(src / "bindings.cpp"), str(src / "common.cu")],
                  build_directory=str(build / "common"), **kwargs)  # fmt: skip
    grid_src = src / "torch_ngp_grid_encoder"
    gridencoder = load("fp_bundlesdf_gridencoder",
                       [str(grid_src / "gridencoder.cu"), str(grid_src / "bindings.cpp")],
                       build_directory=str(build / "gridencoder"), **kwargs)  # fmt: skip

    # Where the fork's imports look: `import gridencoder` (grid.py), `from mycuda import common`
    # (Utils.py, with bundlesdf/ on sys.path) and `common` from `from Utils import *`.
    for folder in (root / "bundlesdf", root):
        if str(folder) not in sys.path:
            sys.path.append(str(folder))
    sys.modules["gridencoder"] = gridencoder
    mycuda = importlib.import_module("mycuda")
    mycuda.common = common
    sys.modules["mycuda.common"] = common
    utils = importlib.import_module("Utils")
    utils.common = common
    # Its texturing calls Trimesh.remove_duplicate_faces, which trimesh 4 removed.
    if not hasattr(trimesh.Trimesh, "remove_duplicate_faces"):
        trimesh.Trimesh.remove_duplicate_faces = lambda self: self.update_faces(self.unique_faces())
    _run_nerf = importlib.import_module("run_nerf")
    logging.getLogger().setLevel(logging.WARNING)  # Utils reloads logging at INFO
    return _run_nerf


def _patched_sources(src: Path, dest: Path) -> Path:
    """A copy of the fork's mycuda sources that compiles with torch 2.x: ``AT_DISPATCH_*``
    takes ``tensor.scalar_type()`` now, not the removed ``tensor.type()``."""
    for path in sorted(src.rglob("*")):
        if path.suffix not in (".cu", ".cpp", ".h") or "__pycache__" in path.parts:
            continue
        text = re.sub(r"(AT_DISPATCH_\w+\(\s*\w+)\.type\(\)", r"\1.scalar_type()", path.read_text())
        out = dest / path.relative_to(src)
        out.parent.mkdir(parents=True, exist_ok=True)
        if not out.exists() or out.read_text() != text:  # unchanged: no rebuild
            out.write_text(text)
    return dest


def field_config(overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """FoundationPose's LINEMOD neural-field config, with ``overrides``."""
    with open(foundationpose_root() / "bundlesdf" / "config_linemod.yml") as f:
        cfg = yaml.safe_load(f)
    cfg.update(overrides or {})
    return cfg


def object_scale(
    depths: np.ndarray, masks: np.ndarray, cam_in_obs: np.ndarray, K: np.ndarray, diameter: float
) -> float:
    """How much to scale the views by for the object to be ``diameter`` across: its extent from
    the views' masked depth, in its own frame (2nd to 98th percentile)."""
    points = []
    for depth, mask, cam_in_ob in zip(depths, masks, cam_in_obs, strict=True):
        v, u = np.nonzero(mask & (depth > 0.001))
        z = depth[v, u]
        cam = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], axis=1)
        points.append(cam @ cam_in_ob[:3, :3].T + cam_in_ob[:3, 3])
    points = np.concatenate(points)
    if len(points) < 10:
        raise ValueError("the reference views have almost no depth in their masks")
    lo, hi = np.percentile(points, [2, 98], axis=0)
    return max(1.0, diameter / float(np.linalg.norm(hi - lo)))


def rebuild(
    rgbs: np.ndarray,
    depths: np.ndarray,
    masks: np.ndarray,
    cam_in_obs: np.ndarray,
    K: np.ndarray,
    work_dir: str | Path,
    field_diameter: float = 0.3,
    overrides: dict[str, Any] | None = None,
) -> trimesh.Trimesh:
    """A textured mesh, in the object's frame, from views of it.

    ``rgbs`` (N, H, W, 3) uint8, ``depths`` (N, H, W) m, ``masks`` (N, H, W) bool, ``cam_in_obs``
    (N, 4, 4) each view's camera in the object's frame (OpenCV axes), ``K`` the views' camera.
    """
    run_nerf = load_bundlesdf()
    rgbs = np.ascontiguousarray(rgbs, dtype=np.uint8)
    masks = np.asarray(masks, dtype=bool)
    depths = np.where(masks, np.asarray(depths, dtype=np.float64), 0.0)
    cam_in_obs = np.asarray(cam_in_obs, dtype=np.float64).copy()
    scale = object_scale(depths, masks, cam_in_obs, K, field_diameter)
    depths = depths * scale
    cam_in_obs[:, :3, 3] *= scale
    far = float(depths.max()) * 1.5
    cfg = field_config({"far": max(far, 2.0), **(overrides or {})})
    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    mesh = run_nerf.run_neural_object_field(
        cfg, np.asarray(K, dtype=np.float64), rgbs, depths, masks.astype(np.uint8) * 255,
        cam_in_obs, debug=0, save_dir=str(work_dir),
    )  # fmt: skip
    mesh.apply_scale(1.0 / scale)
    return mesh
