"""FoundationPose (the ll4ma-lab fork) for every known object: register, refine, track, render.

Importing FoundationPose changes this process: it makes CUDA float tensors torch's default (in its
refiner), turns cuDNN's autotuning off, reloads ``logging`` at INFO and adds its folders to
``sys.path``. So it's imported only when a :class:`FoundationPoseRunner` is built, and its logging
is set back to warnings.
"""

from __future__ import annotations

import logging
import os
import tempfile
from dataclasses import dataclass

import numpy as np
import torch

from .config import FoundationPoseConfig
from .frames import Frame
from .objects import ObjectLibrary, ObjectModel


@dataclass
class PreparedFrame:
    """A frame as FoundationPose's refiner takes it, with its depth filtered once."""

    frame: Frame
    depth: torch.Tensor  # (H, W), eroded and bilateral-filtered, m
    xyz_map: torch.Tensor  # (H, W, 3)


class FoundationPoseRunner:
    """One scorer, one refiner and one rasterizer, shared by one FoundationPose per object."""

    def __init__(
        self, library: ObjectLibrary, config: FoundationPoseConfig | None = None,
        verbose: bool = False,
    ) -> None:  # fmt: skip
        import estimater  # FoundationPose: needs its venv's packages and weights

        logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, force=True)
        self._fp = estimater
        self.library = library
        self.config = config or FoundationPoseConfig()
        self.scorer = estimater.ScorePredictor()
        self.refiner = estimater.PoseRefinePredictor()
        self.glctx = estimater.dr.RasterizeCudaContext()
        self._debug_dir = tempfile.mkdtemp(prefix="ll4ma_pose_fp_")
        self.estimators = {obj.name: self._estimator(obj) for obj in library}

    def _estimator(self, obj: ObjectModel):
        mesh = obj.mesh.copy()
        est = self._fp.FoundationPose(
            model_pts=mesh.vertices,
            model_normals=mesh.vertex_normals,
            symmetry_tfs=obj.symmetry_tfs,
            mesh=mesh,
            scorer=self.scorer,
            refiner=self.refiner,
            glctx=self.glctx,
            debug=0,
            debug_dir=self._debug_dir,
        )
        if est.mesh_path and os.path.exists(est.mesh_path):
            os.remove(est.mesh_path)  # a copy of the mesh FoundationPose keeps for debugging
        # Its poses are of the mesh centered on its bounding box: theirs @ to_center = ours.
        to_center = np.eye(4)
        to_center[:3, 3] = -est.model_center
        est._ll4ma_to_center = to_center
        return est

    # ------------------------------------------------------------------ one object at a time
    def register(
        self, name: str, frame: Frame, mask: np.ndarray, iterations: int | None = None
    ) -> tuple[np.ndarray, float] | None:
        """FoundationPose's search for the object in the mask: (pose, score), or None if the mask
        has too little depth."""
        est = self.estimators[name]
        mask = np.asarray(mask, dtype=bool)
        if (mask & (frame.depth >= 0.001)).sum() < 16:
            return None
        if self.config.tint_bare_meshes and self.library[name].bare:
            self.tint(name, frame.rgb, mask)
        pose = est.register(
            K=frame.K,
            rgb=frame.rgb,
            depth=frame.depth,
            ob_mask=mask,
            iteration=iterations or self.config.register_iterations,
        )
        return np.asarray(pose, dtype=float), float(est.scores[0])

    def tint(self, name: str, rgb: np.ndarray, mask: np.ndarray) -> None:
        """Colors a bare mesh with the mask's median color (FoundationPose compares colors)."""
        est = self.estimators[name]
        color = np.median(rgb[mask], axis=0) / 255.0
        n = len(est.mesh_tensors["pos"])
        est.mesh_tensors["vertex_color"] = (
            torch.as_tensor(color, dtype=torch.float, device="cuda").reshape(1, 3).repeat(n, 1)
        )

    # ------------------------------------------------------------------ batched
    def prepare(self, frame: Frame) -> PreparedFrame:
        """Filters the depth as FoundationPose does before refining (once per frame)."""
        fp = self._fp
        depth = torch.as_tensor(frame.depth, device="cuda", dtype=torch.float)
        depth = fp.erode_depth(depth, radius=2, device="cuda")
        depth = fp.bilateral_filter_depth(depth, radius=2, device="cuda")
        K = torch.as_tensor(frame.K, dtype=torch.float, device="cuda")
        xyz_map = fp.depth2xyzmap_batch(depth[None], K[None], zfar=np.inf)[0]
        return PreparedFrame(frame, depth, xyz_map)

    def refine(
        self, name: str, prepared: PreparedFrame, poses: np.ndarray, iterations: int | None = None
    ) -> np.ndarray:
        """FoundationPose's refiner from (N, 4, 4) poses of one object, in one batch: tracking, or
        refining starting poses. Returns (N, 4, 4)."""
        poses = np.asarray(poses, dtype=float).reshape(-1, 4, 4)
        if len(poses) == 0:
            return poses
        est = self.estimators[name]
        to_center = est._ll4ma_to_center
        out, _ = self.refiner.predict(
            mesh=est.mesh,
            mesh_tensors=est.mesh_tensors,
            rgb=prepared.frame.rgb,
            depth=prepared.depth,
            K=prepared.frame.K,
            ob_in_cams=poses @ np.linalg.inv(to_center),
            normal_map=None,
            xyz_map=prepared.xyz_map,
            mesh_diameter=est.diameter,
            glctx=self.glctx,
            iteration=iterations or self.config.track_iterations,
            get_vis=False,
        )
        return out.detach().cpu().numpy().astype(float) @ to_center

    def render_depth(self, name: str, poses: np.ndarray, K: np.ndarray, height: int, width: int
                     ) -> torch.Tensor:  # fmt: skip
        """(N, H, W) depth of the object at each pose, m, 0 where it isn't (on the GPU)."""
        est = self.estimators[name]
        centered = np.asarray(poses, dtype=float).reshape(-1, 4, 4) @ np.linalg.inv(
            est._ll4ma_to_center
        )
        _, depth, _ = self._fp.nvdiffrast_render(
            K=K,
            H=height,
            W=width,
            ob_in_cams=torch.as_tensor(centered, dtype=torch.float, device="cuda"),
            glctx=self.glctx,
            mesh_tensors=est.mesh_tensors,
        )
        return depth
