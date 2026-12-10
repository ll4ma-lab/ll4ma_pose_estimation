from pathlib import Path

from ll4ma_pose_estimation.paths import cache_dir, huggingface_cache


def test_cache_dir_defaults_to_checkout_weights_folder(monkeypatch):
    monkeypatch.delenv("LL4MA_POSE_CACHE", raising=False)
    repo = Path(__file__).resolve().parents[1]
    assert cache_dir() == repo / "weights"
    assert huggingface_cache() == repo / "weights" / "huggingface"


def test_cache_dir_from_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("LL4MA_POSE_CACHE", str(tmp_path))
    assert cache_dir() == tmp_path
