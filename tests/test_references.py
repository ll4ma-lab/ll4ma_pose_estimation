"""Reference views: the store, the objects' YAML per representation, and capture (with fakes)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import torch
import trimesh
import yaml

from ll4ma_pose_estimation import ObjectLibrary, PoseConfig
from ll4ma_pose_estimation.config import ReferenceConfig
from ll4ma_pose_estimation.matching import Match
from ll4ma_pose_estimation.references import ReferenceStore, capture
from ll4ma_pose_estimation.structures import ObjectPose
from synthetic import K, lie_flat, render


def _frame_and_segments():
    box = trimesh.creation.box(extents=(0.06, 0.03, 0.02))
    poses = [lie_flat(-0.06, 0.0, 0.0, 0.01), lie_flat(0.06, 0.0, 0.5, 0.01),
             lie_flat(0.0, 0.08, 1.0, 0.01)]  # fmt: skip
    frame, seg = render([box] * 3, poses)
    return frame, seg, poses


def test_store_round_trip(tmp_path):
    frame, seg, poses = _frame_and_segments()
    store = ReferenceStore(tmp_path / "refs")
    assert store.views == [] and store.K is None
    index = store.add_frame(frame)
    mask = seg.mask(1)
    middle = int(np.nonzero(mask)[1].mean())
    view = store.add_view(index, "box", 1, mask, mask & (np.arange(mask.shape[1]) < middle),
                          poses[0], 0.95, 0.9)  # fmt: skip
    assert index == 0 and view.key == "0000_01"
    again = ReferenceStore(tmp_path / "refs")
    assert again.views == [view] and again.views_of("other") == []
    assert np.allclose(again.views[0].pose, poses[0], atol=1e-6)
    assert np.allclose(again.K, K)
    stored = again.frame(0)
    assert np.array_equal(stored.rgb, frame.rgb)
    assert np.allclose(stored.depth, frame.depth, atol=6e-4)  # mm
    seg_mask, object_mask = again.masks(view)
    assert np.array_equal(seg_mask, mask) and object_mask.sum() < mask.sum()
    assert again.add_frame(frame) == 1
    other = type(frame)(frame.rgb, frame.depth, K * [[1.1], [1.1], [1]])
    with pytest.raises(ValueError, match="another camera"):
        again.add_frame(other)


class _Runner:
    def prepare(self, frame):
        return "prepared"

    def render_depth(self, name, poses, K, height, width):
        depth = torch.zeros((1, height, width))
        depth[0, :, :320] = 0.5  # the "model" covers the image's left half
        return depth


class _Estimator:
    """Segment 1 passes; 2's match scores too low; 3's pose doesn't explain its segment."""

    matcher = object()
    runner = _Runner()

    def __init__(self, poses):
        self.poses = poses

    def match(self, frame, segmentation):
        return [Match(label, "box", self.poses[label - 1], score, 1.0, score, True)
                for label, score in ((1, 0.95), (2, 0.85), (3, 0.95))]  # fmt: skip

    def pose(self, frame, segmentation, matches):
        return [ObjectPose(m.name, m.pose, m.label, m.score) for m in matches]

    def consistency(self, pose, mask, prepared):
        assert prepared == "prepared"
        return 0.5 if pose.label == 3 else 0.9


def test_capture_keeps_well_posed_objects_cut_to_their_silhouette(tmp_path):
    frame, seg, poses = _frame_and_segments()
    store = ReferenceStore(tmp_path / "refs")
    views = capture(store, frame, seg, _Estimator(poses), ReferenceConfig())
    assert [(v.object, v.label) for v in views] == [("box", 1)]
    mask, object_mask = store.masks(views[0])
    assert np.array_equal(mask, seg.mask(1))
    left = np.arange(frame.width) < 320
    assert np.array_equal(object_mask, seg.mask(1) & left)
    assert np.allclose(views[0].pose, poses[0], atol=1e-6)

    class Nothing(_Estimator):
        def match(self, frame, segmentation):
            return []

    assert capture(store, frame, seg, Nothing(poses), ReferenceConfig()) == []
    assert len(list((tmp_path / "refs" / "frames").iterdir())) == 1  # no frame without views

    class NoCad(_Estimator):
        matcher = None

    with pytest.raises(ValueError, match="CAD"):
        capture(store, frame, seg, NoCad(poses), ReferenceConfig())


def _library_yaml(tmp_path, with_mesh=("a", "b")):
    box = trimesh.creation.box(extents=(0.06, 0.03, 0.02))
    box.export(tmp_path / "box.obj")
    objects = [{"name": n, **({"mesh": "box.obj"} if n in with_mesh else {})} for n in ("a", "b")]
    path = tmp_path / "objects.yaml"
    path.write_text(yaml.safe_dump({"references": "refs", "objects": objects}))
    return path


def _build(tmp_path, name, extents=(0.05, 0.02, 0.02)):
    store = ReferenceStore(tmp_path / "refs")
    model = store.model_path(name)
    model.parent.mkdir(parents=True, exist_ok=True)
    trimesh.creation.box(extents=extents).export(model)
    store.crops_dir(name).mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(store.crops_dir(name) / "0000_01.png"), np.full((8, 8, 3), 200, np.uint8))


def test_what_each_representation_needs(tmp_path):
    path = _library_yaml(tmp_path, with_mesh=("a",))
    with pytest.raises(ValueError, match="b: the cad representation needs its CAD model"):
        ObjectLibrary.from_yaml(path)
    with pytest.raises(ValueError, match="a: the image .* reference views.*doesn't exist"):
        ObjectLibrary.from_yaml(path, representation="image")
    (tmp_path / "refs").mkdir()
    with pytest.raises(ValueError, match="a: the image representation needs its rebuilt mesh"):
        ObjectLibrary.from_yaml(path, representation="image")
    _build(tmp_path, "a", extents=(0.05, 0.02, 0.02))
    _build(tmp_path, "b", extents=(0.07, 0.02, 0.02))
    image = ObjectLibrary.from_yaml(path, representation="image")
    assert not image["b"].cad and np.allclose(image["b"].mesh.extents, (0.07, 0.02, 0.02))
    assert image.references is not None and len(image.references.crops("a")) == 1
    with pytest.raises(ValueError, match="b: the both representation needs its CAD model"):
        ObjectLibrary.from_yaml(path, representation="both")
    both = ObjectLibrary.from_yaml(_library_yaml(tmp_path), representation="both")
    assert both["a"].cad and np.allclose(both["a"].mesh.extents, (0.06, 0.03, 0.02))
    # Both poses the CAD model: the crops are enough (build-refs --crops-only).
    ReferenceStore(tmp_path / "refs").model_path("a").unlink()
    assert ObjectLibrary.from_yaml(_library_yaml(tmp_path), representation="both")["a"].cad
    with pytest.raises(ValueError, match="a: the image representation needs its rebuilt mesh"):
        ObjectLibrary.from_yaml(path, representation="image")
    for crop in ReferenceStore(tmp_path / "refs").crops_dir("a").glob("*.png"):
        crop.unlink()
    with pytest.raises(ValueError, match=r"a: the both .* reference crops.*--crops-only"):
        ObjectLibrary.from_yaml(_library_yaml(tmp_path), representation="both")


def test_objects_yaml_without_references(tmp_path):
    (tmp_path / "objects.yaml").write_text(yaml.safe_dump({"objects": [{"name": "a"}]}))
    with pytest.raises(ValueError, match="no 'mesh', and the file no 'references'"):
        ObjectLibrary.from_yaml(tmp_path / "objects.yaml")
    (tmp_path / "objects.yaml").write_text(yaml.safe_dump({"objects": [], "extra": 1}))
    with pytest.raises(ValueError, match="expected 'objects'"):
        ObjectLibrary.from_yaml(tmp_path / "objects.yaml")
    box = trimesh.creation.box(extents=(0.06, 0.03, 0.02))
    box.export(tmp_path / "box.obj")
    (tmp_path / "objects.yaml").write_text(
        yaml.safe_dump({"objects": [{"name": "a", "mesh": "box.obj"}]})
    )
    with pytest.raises(ValueError, match="needs its reference views.*--obj_rep cad"):
        ObjectLibrary.from_yaml(tmp_path / "objects.yaml", representation="both")


def test_representation_config():
    assert PoseConfig().obj_rep == "both"
    with pytest.raises(ValueError, match="obj_rep"):
        PoseConfig.from_dict({"obj_rep": "photos"})
    with pytest.raises(ValueError, match="refine"):
        PoseConfig.from_dict({"obj_rep": "image",
                              "foundationpose": {"mode": "refine"}})  # fmt: skip
    config = PoseConfig.from_dict({"obj_rep": "both", "appearance": {"top_k": 3},
                                   "references": {"field_overrides": {"n_step": 500}}})  # fmt: skip
    assert config.appearance.top_k == 3 and config.references.field_overrides == {"n_step": 500}
