"""The objects to look for: CAD models listed in a YAML file.

```yaml
objects:
  - name: log_2
    mesh: log_2.obj       # relative to this file
    scale: 1.0            # mesh units to meters (0.001 for a mesh in mm)
    symmetry: half_turns  # none | half_turns | a text file of 4x4 matrices, stacked
```

``half_turns``: the identity and 180 degree turns about the mesh's x, y and z axes (through its
bounding box's center), as for a box or a Lincoln Log whose axes are the mesh's.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
import yaml

SYMMETRIES = ("none", "half_turns")
_OBJECT_KEYS = {"name", "mesh", "scale", "symmetry"}


@dataclass
class ObjectModel:
    """One CAD model, in meters, in its mesh's frame.

    ``points``/``normals``: surface samples for matching. ``center``: the bounding box's center.
    ``box_from_mesh``/``box_extents``: its tightest box, for drawing. ``bare``: no texture or colors
    (FoundationPose compares colors, so such a mesh is tinted from the image).
    """

    name: str
    mesh: trimesh.Trimesh
    symmetry_tfs: np.ndarray  # (S, 4, 4), the identity first
    points: np.ndarray  # (P, 3) float32
    normals: np.ndarray  # (P, 3) float32
    center: np.ndarray  # (3,)
    diameter: float
    box_from_mesh: np.ndarray  # 4x4
    box_extents: np.ndarray  # (3,)
    bare: bool
    path: Path | None = None

    @classmethod
    def from_mesh(
        cls,
        name: str,
        mesh: trimesh.Trimesh,
        symmetry: str | np.ndarray | None = None,
        num_points: int = 1000,
        path: Path | None = None,
    ) -> ObjectModel:
        """``mesh`` in meters; ``symmetry`` "none", "half_turns" or (S, 4, 4) matrices."""
        center = mesh.bounds.mean(axis=0)
        points, faces = trimesh.sample.sample_surface(mesh, num_points, seed=0)
        box_from_mesh, box_extents = trimesh.bounds.oriented_bounds(mesh)
        return cls(
            name=name,
            mesh=mesh,
            symmetry_tfs=symmetry_matrices(symmetry, center),
            points=np.asarray(points, dtype=np.float32),
            normals=np.asarray(mesh.face_normals[faces], dtype=np.float32),
            center=center,
            diameter=float(np.linalg.norm(mesh.extents)),
            box_from_mesh=np.asarray(box_from_mesh, dtype=float),
            box_extents=np.asarray(box_extents, dtype=float),
            bare=mesh.visual.kind is None,
            path=path,
        )

    def center_in_camera(self, pose: np.ndarray) -> np.ndarray:
        """Where the object's center is, given its pose."""
        return pose[:3, :3] @ self.center + pose[:3, 3]


class ObjectLibrary:
    """The known objects, by name, in file order."""

    def __init__(self, objects: list[ObjectModel]) -> None:
        names = [o.name for o in objects]
        duplicates = sorted({n for n in names if names.count(n) > 1})
        if duplicates:
            raise ValueError(f"object names must be unique, repeated: {duplicates}")
        if not objects:
            raise ValueError("no objects")
        self._objects = {o.name: o for o in objects}

    @classmethod
    def from_yaml(cls, path: str | Path, num_points: int = 1000) -> ObjectLibrary:
        path = Path(path)
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        if set(data) != {"objects"}:
            raise ValueError(f"{path}: expected one key, 'objects', got {sorted(data)}")
        return cls([_load_object(entry, path.parent, num_points) for entry in data["objects"]])

    def __getitem__(self, name: str) -> ObjectModel:
        return self._objects[name]

    def __iter__(self) -> Iterator[ObjectModel]:
        return iter(self._objects.values())

    def __len__(self) -> int:
        return len(self._objects)

    def __contains__(self, name: object) -> bool:
        return name in self._objects

    @property
    def names(self) -> list[str]:
        return list(self._objects)


def _load_object(entry: dict[str, Any], folder: Path, num_points: int) -> ObjectModel:
    unknown = set(entry) - _OBJECT_KEYS
    if unknown:
        raise ValueError(f"unknown object keys: {sorted(unknown)} (known: {sorted(_OBJECT_KEYS)})")
    for key in ("name", "mesh"):
        if key not in entry:
            raise ValueError(f"an object has no {key!r}: {entry}")
    mesh_path = folder / entry["mesh"]
    mesh = trimesh.load(mesh_path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError(f"{mesh_path}: no triangle mesh")
    scale = float(entry.get("scale", 1.0))
    if scale <= 0:
        raise ValueError(f"{entry['name']}: scale must be positive, got {scale}")
    if scale != 1.0:
        mesh.apply_scale(scale)
    if mesh.extents.max() > 2:
        raise ValueError(
            f"{entry['name']} is {mesh.extents.max():.0f} m across: set its scale to convert "
            "the mesh to meters (0.001 for mm)"
        )
    symmetry = entry.get("symmetry", "none")
    if symmetry not in SYMMETRIES:
        symmetry = np.loadtxt(folder / symmetry).reshape(-1, 4, 4)
    return ObjectModel.from_mesh(str(entry["name"]), mesh, symmetry, num_points, mesh_path)


def symmetry_matrices(symmetry: str | np.ndarray | None, center: np.ndarray) -> np.ndarray:
    """(S, 4, 4) symmetries in the mesh's frame, the identity first."""
    if symmetry is None or (isinstance(symmetry, str) and symmetry == "none"):
        return np.eye(4)[None]
    if isinstance(symmetry, str):
        if symmetry != "half_turns":
            raise ValueError(f"symmetry must be one of {SYMMETRIES} or matrices, got {symmetry!r}")
        tfs = []
        for flips in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
            tf = np.eye(4)
            tf[:3, :3] = np.diag(flips)
            tf[:3, 3] = center - tf[:3, :3] @ center  # about the center, not the origin
            tfs.append(tf)
        return np.stack(tfs)
    tfs = np.asarray(symmetry, dtype=float).reshape(-1, 4, 4)
    rotations = tfs[:, :3, :3]
    if not np.allclose(rotations @ rotations.transpose(0, 2, 1), np.eye(3), atol=1e-4):
        raise ValueError("symmetry matrices must be rigid transforms")
    if not np.allclose(tfs[0], np.eye(4), atol=1e-6):
        tfs = np.concatenate([np.eye(4)[None], tfs])
    return tfs
