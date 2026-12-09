from __future__ import annotations

import numpy as np
import pytest
import trimesh
import yaml
from scipy.spatial import cKDTree

from ll4ma_pose_estimation import ObjectLibrary, PoseConfig
from ll4ma_pose_estimation.objects import symmetry_matrices
from ll4ma_pose_estimation.structures import ObjectPose, matrix_to_quaternion
from synthetic import LOGS


def test_config_defaults_and_nested_yaml(tmp_path):
    path = tmp_path / "pose.yaml"
    path.write_text(yaml.safe_dump({"matching": {"min_score": 0.7},
                                    "foundationpose": {"mode": "refine"}}))  # fmt: skip
    config = PoseConfig.load(path)
    assert config.matching.min_score == 0.7
    assert config.matching.icp_iterations == PoseConfig().matching.icp_iterations
    assert config.foundationpose.mode == "refine"
    assert PoseConfig.from_dict(config.to_dict()) == config
    assert PoseConfig.load(None) == PoseConfig()


@pytest.mark.parametrize(
    "data", [{"matchng": {}}, {"matching": {"min_scor": 1}}, {"foundationpose": {"mode": "x"}}]
)
def test_config_rejects_unknown_keys_and_values(data):
    with pytest.raises(ValueError):
        PoseConfig.from_dict(data)


def test_lincoln_logs():
    library = ObjectLibrary.from_yaml(LOGS)
    assert library.names == ["log_1", "log_2", "log_3", "log_4"]
    lengths = [library[n].box_extents.max() for n in library.names]
    assert np.allclose(lengths, [0.04125, 0.1173, 0.1939, 0.2703], atol=5e-4)
    log = library["log_2"]
    assert log.bare
    assert log.points.shape == (1000, 3) and log.normals.shape == (1000, 3)
    assert np.allclose(np.linalg.norm(log.normals, axis=1), 1, atol=1e-5)
    assert len(log.symmetry_tfs) == 4 and np.allclose(log.symmetry_tfs[0], np.eye(4))
    # Each half turn maps each log onto itself. The CAD's triangles aren't symmetric, so this
    # compares surface samples: turned, they're as near another sample of the surface as unturned
    # ones are (a notch on one side only would put some 5 mm away).
    for name in library.names:
        mesh = library[name].mesh
        a, _ = trimesh.sample.sample_surface(mesh, 20000, seed=0)
        b, _ = trimesh.sample.sample_surface(mesh, 20000, seed=1)
        tree = cKDTree(b)
        spacing = np.percentile(tree.query(a)[0], 99)
        for tf in library[name].symmetry_tfs:
            moved = a @ tf[:3, :3].T + tf[:3, 3]
            assert np.percentile(tree.query(moved)[0], 99) < spacing + 2e-4, name


def _write_box(tmp_path, extents, name="box.obj"):
    trimesh.creation.box(extents=extents).export(tmp_path / name)
    return name


def test_scale_symmetry_file_and_relative_paths(tmp_path):
    (tmp_path / "meshes").mkdir()
    _write_box(tmp_path / "meshes", (40, 20, 10))  # mm
    np.savetxt(
        tmp_path / "sym.txt", symmetry_matrices("half_turns", np.zeros(3))[1:].reshape(-1, 4)
    )
    (tmp_path / "objects.yaml").write_text(yaml.safe_dump({"objects": [
        {"name": "box", "mesh": "meshes/box.obj", "scale": 0.001, "symmetry": "sym.txt"},
    ]}))  # fmt: skip
    box = ObjectLibrary.from_yaml(tmp_path / "objects.yaml")["box"]
    assert np.allclose(sorted(box.box_extents), [0.01, 0.02, 0.04])
    assert len(box.symmetry_tfs) == 4  # the identity is added first
    assert np.allclose(box.symmetry_tfs[0], np.eye(4))


@pytest.mark.parametrize(
    "entry, message",
    [
        ({"name": "box", "mesh": "box.obj", "colour": 1}, "unknown object keys"),
        ({"mesh": "box.obj"}, "no 'name'"),
        ({"name": "box", "mesh": "box.obj", "scale": 1000}, "set its scale"),
        ({"name": "box", "mesh": "box.obj", "scale": -1}, "positive"),
    ],
)
def test_bad_objects(tmp_path, entry, message):
    _write_box(tmp_path, (0.04, 0.02, 0.01))
    (tmp_path / "objects.yaml").write_text(yaml.safe_dump({"objects": [entry]}))
    with pytest.raises(ValueError, match=message):
        ObjectLibrary.from_yaml(tmp_path / "objects.yaml")


def test_duplicate_names(tmp_path):
    _write_box(tmp_path, (0.04, 0.02, 0.01))
    entry = {"name": "box", "mesh": "box.obj"}
    (tmp_path / "objects.yaml").write_text(yaml.safe_dump({"objects": [entry, entry]}))
    with pytest.raises(ValueError, match="unique"):
        ObjectLibrary.from_yaml(tmp_path / "objects.yaml")


def test_pose_to_dict_quaternion():
    angle = 0.7
    pose = np.eye(4)
    pose[:3, :3] = [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0],
                    [0, 0, 1]]  # fmt: skip
    pose[:3, 3] = [0.1, -0.2, 0.5]
    d = ObjectPose("log_2", pose, label=3, match_score=0.9, track_id=7).to_dict()
    assert d["position"] == [0.1, -0.2, 0.5] and d["track_id"] == 7 and d["fp_score"] is None
    assert np.allclose(d["quaternion_xyzw"], [0, 0, np.sin(angle / 2), np.cos(angle / 2)])
    assert np.allclose(matrix_to_quaternion(np.diag([1.0, -1, -1])), [1, 0, 0, 0])
    yaml.safe_dump(d)  # plain types
