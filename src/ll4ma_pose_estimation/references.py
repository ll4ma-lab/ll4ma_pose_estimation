"""Reference views of the objects: what the image representation knows them by.

A reference view is one object in one captured frame: the frame's RGB-D, the object's masks and
its pose. ``ll4ma-pose capture-refs`` takes them from live frames posed with the CAD
representation; ``ll4ma-pose build-refs`` turns each object's views into the two things the image
representation uses: crops of the object, to tell it apart by its look, and a textured mesh
rebuilt from the views by FoundationPose's neural object field, to pose and track it.

```
refs/
  K.txt                       the camera (one per store: views from another are refused)
  views.yaml                  one entry per view (see View)
  frames/0000/rgb.png         a captured frame (several objects' views share it)
  frames/0000/depth.png       uint16, mm
  masks/0000_03.png           frame 0's segment 3: the segment's mask
  masks/0000_03_object.png    ... and the object's pixels in it (the mask cut to the posed CAD
                              model's silhouette: no table bleeding in), for the neural field
  review/0000.jpg             what frame 0's views were labeled as, to check them
  log_2/crops/0000_03.png     build-refs: the view's crop (as appearance matching sees segments)
  log_2/model/model.obj       build-refs: the rebuilt mesh (+ its material and texture)
  log_2/field/                build-refs --keep-field: the neural field's working files
```

Only the crops and the rebuilt models are needed at run time; ``frames/``, ``masks/`` and the
fields' working files are big and only needed to build them again.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml

from .frames import Frame


@dataclass
class View:
    """One object in one frame. ``cam_in_ob``: the camera in the object's (mesh) frame, 4x4."""

    object: str
    frame: int
    label: int
    mask: str  # relative to the store
    object_mask: str
    cam_in_ob: list[list[float]]
    match_score: float
    consistency: float

    @property
    def key(self) -> str:
        return f"{self.frame:04d}_{self.label:02d}"

    @property
    def pose(self) -> np.ndarray:
        """The object in the camera, 4x4."""
        return np.linalg.inv(np.asarray(self.cam_in_ob, dtype=float))


class ReferenceStore:
    """A folder of reference views (see the module's docs)."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        path = self.root / "views.yaml"
        data = yaml.safe_load(path.read_text()) if path.exists() else None
        self.views: list[View] = [View(**v) for v in (data or {}).get("views", [])]

    # ------------------------------------------------------------------ reading
    @property
    def K(self) -> np.ndarray | None:
        path = self.root / "K.txt"
        return np.loadtxt(path).reshape(3, 3) if path.exists() else None

    def views_of(self, name: str) -> list[View]:
        return [v for v in self.views if v.object == name]

    def frame(self, index: int) -> Frame:
        folder = self.root / "frames" / f"{index:04d}"
        rgb = cv2.imread(str(folder / "rgb.png"), cv2.IMREAD_COLOR)[..., ::-1]
        depth = cv2.imread(str(folder / "depth.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
        return Frame(rgb, depth / 1000.0, self.K)

    def masks(self, view: View) -> tuple[np.ndarray, np.ndarray]:
        """The view's segment mask and its object mask, (H, W) bool."""
        return tuple(
            cv2.imread(str(self.root / path), cv2.IMREAD_GRAYSCALE) > 0
            for path in (view.mask, view.object_mask)
        )  # type: ignore[return-value]

    def model_path(self, name: str) -> Path:
        return self.root / name / "model" / "model.obj"

    def crops_dir(self, name: str) -> Path:
        return self.root / name / "crops"

    def crops(self, name: str) -> list[np.ndarray]:
        """The object's reference crops (RGB), as build-refs wrote them."""
        return [cv2.imread(str(p), cv2.IMREAD_COLOR)[..., ::-1].copy()
                for p in sorted(self.crops_dir(name).glob("*.png"))]  # fmt: skip

    # ------------------------------------------------------------------ writing
    def add_frame(self, frame: Frame) -> int:
        """Stores the frame; returns its index. Views from another camera are refused."""
        K = self.K
        if K is not None and not np.allclose(K, frame.K, atol=1e-3):
            raise ValueError(f"{self.root} holds views from another camera (K {K.tolist()}): "
                             "use one store per camera and resolution")  # fmt: skip
        self.root.mkdir(parents=True, exist_ok=True)
        if K is None:
            np.savetxt(self.root / "K.txt", frame.K)
        frames = self.root / "frames"
        index = len(list(frames.glob("[0-9]*"))) if frames.exists() else 0
        folder = frames / f"{index:04d}"
        folder.mkdir(parents=True)
        cv2.imwrite(str(folder / "rgb.png"), np.ascontiguousarray(frame.rgb[..., ::-1]))
        depth_mm = np.clip(np.round(frame.depth * 1000.0), 0, 65535).astype(np.uint16)
        cv2.imwrite(str(folder / "depth.png"), depth_mm)
        return index

    def add_view(
        self,
        frame: int,
        name: str,
        label: int,
        mask: np.ndarray,
        object_mask: np.ndarray,
        pose: np.ndarray,
        match_score: float,
        consistency: float,
    ) -> View:
        """A view of object ``name`` (segment ``label``, posed at ``pose``) in stored frame
        ``frame``; written to views.yaml at once."""
        (self.root / "masks").mkdir(parents=True, exist_ok=True)
        key = f"{frame:04d}_{label:02d}"
        paths = (f"masks/{key}.png", f"masks/{key}_object.png")
        for path, m in zip(paths, (mask, object_mask), strict=True):
            cv2.imwrite(str(self.root / path), np.asarray(m, dtype=np.uint8) * 255)
        view = View(
            object=name, frame=frame, label=int(label), mask=paths[0], object_mask=paths[1],
            cam_in_ob=np.linalg.inv(np.asarray(pose, dtype=float)).round(7).tolist(),
            match_score=round(float(match_score), 4), consistency=round(float(consistency), 4),
        )  # fmt: skip
        self.views.append(view)
        self.save()
        return view

    def save(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        with open(self.root / "views.yaml", "w") as f:
            yaml.safe_dump({"views": [asdict(v) for v in self.views]}, f, sort_keys=False,
                           default_flow_style=None)  # fmt: skip


# ---------------------------------------------------------------------- capture-refs
def capture(store: ReferenceStore, frame: Frame, segmentation, estimator, config) -> list[View]:
    """Stores the objects ``estimator`` (CAD representation) poses in the frame as reference
    views: those whose CAD match scored at least ``config.min_match_score`` and whose pose explains
    at least ``config.min_consistency`` of their segment. The frame is stored only if one is."""
    if estimator.matcher is None:
        raise ValueError("reference views are posed with the CAD models: use the cad or both "
                         "representation")  # fmt: skip
    matches = [m for m in estimator.match(frame, segmentation)
               if m.accepted and m.score >= config.min_match_score]  # fmt: skip
    poses = estimator.pose(frame, segmentation, matches)
    if not poses:
        return []
    prepared = estimator.runner.prepare(frame)
    kept = []
    for p in poses:
        mask = segmentation.mask(p.label)
        consistency = estimator.consistency(p, mask, prepared)
        if consistency < config.min_consistency:
            continue
        rendered = estimator.runner.render_depth(p.name, p.pose[None], frame.K, frame.height,
                                                 frame.width)  # fmt: skip
        silhouette = rendered[0].cpu().numpy() > 0
        kept.append((p, mask, mask & silhouette, consistency))
    if not kept:
        return []
    index = store.add_frame(frame)
    return [store.add_view(index, p.name, p.label, mask, object_mask, p.pose, p.match_score, c)
            for p, mask, object_mask, c in kept]  # fmt: skip


# ---------------------------------------------------------------------- build-refs
def write_crops(store: ReferenceStore, name: str, crop_size: int, context: float) -> int:
    """Each of the object's views as appearance matching sees a segment (from the segment's mask);
    returns how many."""
    from .appearance import segment_crop

    folder = store.crops_dir(name)
    if folder.exists():
        for old in folder.glob("*.png"):
            old.unlink()
    folder.mkdir(parents=True, exist_ok=True)
    views = store.views_of(name)
    for view in views:
        rgb = store.frame(view.frame).rgb
        mask, _ = store.masks(view)
        crop = segment_crop(rgb, mask, crop_size, context)
        cv2.imwrite(str(folder / f"{view.key}.png"), np.ascontiguousarray(crop[..., ::-1]))
    return len(views)


def rebuild_mesh(store: ReferenceStore, name: str, config, keep_field: bool = False):
    """The object's mesh rebuilt from its views (FoundationPose's neural field), written to
    ``store.model_path(name)``; returns it. The field's working files (~600 MB, in
    ``<name>/field/``) are deleted unless ``keep_field``."""
    import shutil

    from .neural_field import rebuild

    views = store.views_of(name)
    if not views:
        raise ValueError(f"{store.root} has no views of {name} (ll4ma-pose capture-refs)")
    frames: dict[int, Frame] = {}
    rgbs, depths, masks, cam_in_obs = [], [], [], []
    for view in views:
        if view.frame not in frames:
            frames[view.frame] = store.frame(view.frame)
        frame = frames[view.frame]
        _, object_mask = store.masks(view)
        rgbs.append(frame.rgb)
        depths.append(frame.depth)
        masks.append(object_mask)
        cam_in_obs.append(np.asarray(view.cam_in_ob, dtype=float))
    mesh = rebuild(np.stack(rgbs), np.stack(depths), np.stack(masks), np.stack(cam_in_obs),
                   store.K, store.root / name / "field", config.field_diameter,
                   config.field_overrides)  # fmt: skip
    path = store.model_path(name)
    if path.parent.exists():
        for old in path.parent.iterdir():
            old.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(path)
    if not keep_field:
        shutil.rmtree(store.root / name / "field", ignore_errors=True)
    return mesh
