"""Telling objects apart by their look, and the both representation's agreement."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
import trimesh
import yaml

from ll4ma_pose_estimation import ObjectLibrary
from ll4ma_pose_estimation.appearance import AppearanceMatcher, segment_crop
from ll4ma_pose_estimation.config import AppearanceConfig
from ll4ma_pose_estimation.estimator import agree
from ll4ma_pose_estimation.matching import Match
from ll4ma_pose_estimation.paths import huggingface_cache
from ll4ma_pose_estimation.references import ReferenceStore
from synthetic import lie_flat, render

RED, BLUE, GRAY = (200, 30, 30), (30, 30, 200), (120, 120, 120)


def test_segment_crop_is_a_masked_square():
    rgb = np.full((100, 200, 3), 255, np.uint8)
    mask = np.zeros((100, 200), bool)
    mask[40:50, 20:80] = True  # 60 x 10 px
    crop = segment_crop(rgb, mask, 64, context=0.0)
    assert crop.shape == (64, 64, 3)
    rows = np.nonzero(crop.any(axis=(1, 2)))[0]
    cols = np.nonzero(crop.any(axis=(0, 2)))[0]
    assert cols.min() == 0 and cols.max() == 63  # the long side fills the square
    assert 8 <= len(rows) <= 13 and abs(rows.mean() - 31.5) < 2  # proportions kept, centered
    # Past the image's edge: padded black, the mask still centered.
    edge = np.zeros((100, 200), bool)
    edge[0:10, 0:30] = True
    crop = segment_crop(rgb, edge, 30, context=0.0)
    assert crop[15, 15].any() and not crop[:5].any()
    assert not segment_crop(rgb, np.zeros_like(mask), 16).any()


def _mean_color(crops: np.ndarray) -> np.ndarray:
    """A stand-in for DINOv2: the unit mean color of each crop's non-black pixels."""
    out = []
    for crop in np.asarray(crops, dtype=float):
        lit = crop[crop.sum(-1) > 0]
        v = lit.mean(0) if len(lit) else np.ones(3)
        out.append(v / np.linalg.norm(v))
    return np.array(out)


def _library(tmp_path, crops: dict[str, list[tuple[int, int, int]]]) -> ObjectLibrary:
    tmp_path.mkdir(parents=True, exist_ok=True)
    box = trimesh.creation.box(extents=(0.06, 0.03, 0.02))
    box.export(tmp_path / "box.obj")
    store = ReferenceStore(tmp_path / "refs")
    for name, colors in crops.items():
        store.crops_dir(name).mkdir(parents=True)
        for i, color in enumerate(colors):
            crop = np.zeros((32, 32, 3), np.uint8)
            crop[8:24, 4:28] = color
            cv2.imwrite(str(store.crops_dir(name) / f"{i:04d}_01.png"), crop[..., ::-1])
    path = tmp_path / "objects.yaml"
    path.write_text(yaml.safe_dump({"references": "refs", "objects": [
        {"name": n, "mesh": "box.obj"} for n in crops]}))  # fmt: skip
    return ObjectLibrary.from_yaml(path)


def _scene(colors):
    box = trimesh.creation.box(extents=(0.06, 0.03, 0.02))
    poses = [lie_flat(-0.1 + 0.1 * i, 0.0, 0.3 * i, 0.01) for i in range(len(colors))]
    frame, seg = render([box] * len(colors), poses)
    for label, color in enumerate(colors, start=1):
        frame.rgb[seg.labels == label] = color
    return frame, seg


def test_matching_by_look(tmp_path):
    library = _library(tmp_path, {"red": [RED, (180, 40, 40)], "blue": [BLUE]})
    matcher = AppearanceMatcher(library, AppearanceConfig(min_similarity=0.9), embed=_mean_color)
    frame, seg = _scene([BLUE, RED, GRAY])
    matches = {m.label: m for m in matcher.match(frame, seg)}
    assert matches[1].name == "blue" and matches[1].accepted and matches[1].pose is None
    assert matches[2].name == "red" and matches[2].accepted
    assert matches[2].scores["red"] > 0.99 > 0.5 > matches[2].scores["blue"]
    assert not matches[3].accepted  # gray: like neither (0.58)

    # Too close to call: equally like both.
    alike = _library(tmp_path / "alike", {"red": [RED], "also_red": [RED]})
    matcher = AppearanceMatcher(alike, AppearanceConfig(min_similarity=0.5), embed=_mean_color)
    assert not any(m.accepted for m in matcher.match(frame, seg))


def test_top_k_similarities(tmp_path):
    library = _library(tmp_path, {"a": [RED, RED, RED], "b": [BLUE]})
    e = np.eye(3)
    references = np.stack([e[0], e[1], e[1], e[2]])  # a: x, y, y; b: z

    def matcher(top_k):
        m = AppearanceMatcher(library, AppearanceConfig(top_k=top_k, min_similarity=0.0,
                                                        margin=0.0), embed=_mean_color)  # fmt: skip
        m.references = references
        return m

    (one,) = matcher(1).match_descriptors([7], e[[0]])
    (two,) = matcher(2).match_descriptors([7], e[[0]])
    assert one.label == 7 and one.scores == {"a": 1.0, "b": 0.0}
    assert two.scores["a"] == pytest.approx(0.5)


def test_matching_by_look_needs_crops(tmp_path):
    library = _library(tmp_path, {"red": [RED], "blue": []})
    with pytest.raises(ValueError, match=r"no reference crops for \['blue'\]"):
        AppearanceMatcher(library, embed=_mean_color)


def _match(label, name, accepted=True, pose=True):
    return Match(label, name, np.eye(4) if pose else None, 0.9, 0.9, 1.0, accepted)


def test_both_must_agree():
    cad = [_match(1, "log_2"), _match(2, "log_2"), _match(3, "log_1"), _match(4, "log_1", False)]
    image = [_match(1, "log_2", pose=False), _match(2, "log_1", pose=False),
             _match(4, "log_1", pose=False), _match(5, "log_2", pose=False)]  # fmt: skip
    out = {m.label: m for m in agree(cad, image)}
    assert sorted(out) == [1, 2, 3, 4, 5]
    assert out[1].accepted and out[1].pose is not None and out[1].image.name == "log_2"
    assert not out[2].accepted  # they disagree
    assert not out[3].accepted and out[3].image is None  # the look didn't try it
    assert not out[4].accepted  # the shape rejected it
    assert not out[5].accepted and out[5].pose is None  # no model the segment's size


def _dinov2_cached() -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    config = AppearanceConfig()
    found = try_to_load_from_cache(
        config.model, "config.json", revision=config.revision, cache_dir=huggingface_cache()
    )
    return isinstance(found, str)


@pytest.mark.gpu
@pytest.mark.skipif(not _dinov2_cached(), reason="DINOv2 isn't in weights/huggingface")
def test_dinov2_tells_logs_from_boxes(tmp_path):
    from synthetic import logs

    library_logs = logs()
    log, box = library_logs["log_2"].mesh, trimesh.creation.box(extents=(0.05, 0.05, 0.03))
    store = ReferenceStore(tmp_path / "refs")
    for name, mesh, color in (("log", log, (170, 120, 70)), ("box", box, (60, 90, 200))):
        store.crops_dir(name).mkdir(parents=True)
        for i, yaw in enumerate(np.linspace(0, np.pi, 6, endpoint=False)):
            frame, seg = render([mesh], [lie_flat(0.0, 0.0, yaw, 0.01)])
            frame.rgb[seg.labels == 1] = color
            crop = segment_crop(frame.rgb, seg.mask(1), 224)
            cv2.imwrite(str(store.crops_dir(name) / f"{i:04d}_01.png"), crop[..., ::-1])
        mesh.export(tmp_path / f"{name}.obj")
    (tmp_path / "objects.yaml").write_text(yaml.safe_dump({"references": "refs", "objects": [
        {"name": n, "mesh": f"{n}.obj"} for n in ("log", "box")]}))  # fmt: skip
    library = ObjectLibrary.from_yaml(tmp_path / "objects.yaml")
    matcher = AppearanceMatcher(library, AppearanceConfig(), device="cuda")
    frame, seg = render([box, log], [lie_flat(-0.08, 0.02, 0.7, 0.01),
                                     lie_flat(0.07, -0.03, 2.0, 0.01)])  # fmt: skip
    frame.rgb[seg.labels == 1] = (60, 90, 200)
    frame.rgb[seg.labels == 2] = (170, 120, 70)
    matches = {m.label: m for m in matcher.match(frame, seg)}
    assert matches[1].name == "box" and matches[1].accepted, matches[1]
    assert matches[2].name == "log" and matches[2].accepted, matches[2]
