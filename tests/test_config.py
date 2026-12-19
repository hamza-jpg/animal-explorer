"""Checks for the shared settings in src/config.py."""

import importlib
import random

import numpy as np
import pytest

import config


def test_seed_is_42():
    assert config.SEED == 42


def test_split_ratios_are_70_15_15():
    assert config.SPLIT_RATIOS == {"train": 0.70, "val": 0.15, "test": 0.15}
    assert sum(config.SPLIT_RATIOS.values()) == pytest.approx(1.0)


def test_ten_unique_classes():
    assert config.NUM_CLASSES == 10
    assert len(set(config.CLASSES)) == 10


@pytest.fixture
def default_config(monkeypatch):
    """config reloaded with no environment overrides, restored afterwards."""
    for name in ("DATA_DIR", "MODEL_CHECKPOINT", "CHROMA_DIR", "EMBEDDING_MODEL", "TOP_K"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr("dotenv.load_dotenv", lambda *a, **k: False)
    yield importlib.reload(config)
    monkeypatch.undo()
    importlib.reload(config)


def test_default_paths_live_inside_the_repo(default_config):
    config = default_config
    for path in (config.DATA_DIR, config.RESULTS_DIR, config.MODELS_DIR, config.CHROMA_DIR):
        assert config.ROOT_DIR in path.parents


def test_knowledge_base_jsonl_exists():
    assert config.KB_PATH.is_file()


def test_absolute_env_path_is_kept(monkeypatch, tmp_path):
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert config._path("DATA_DIR", "data") == tmp_path


def test_model_settings_match_the_plan(default_config):
    config = default_config
    assert config.MODEL_NAME == "resnet18"
    assert config.IMAGE_SIZE == 224
    assert config.BATCH_SIZE == 32
    assert 5 <= config.EPOCHS <= 10
    assert config.SELECTION_METRIC == "val_macro_f1"
    assert config.EMBEDDING_MODEL.endswith("all-MiniLM-L6-v2")


def test_set_seed_makes_python_and_numpy_repeatable():
    config.set_seed()
    first = (random.random(), np.random.rand(3).tolist())
    config.set_seed()
    second = (random.random(), np.random.rand(3).tolist())
    assert first == second


def test_set_seed_makes_torch_repeatable():
    import torch

    config.set_seed()
    first = torch.rand(3)
    config.set_seed()
    second = torch.rand(3)
    assert torch.equal(first, second)
    assert torch.backends.cudnn.deterministic is True
    assert torch.are_deterministic_algorithms_enabled()


def test_set_seed_can_turn_determinism_off():
    import torch

    config.set_seed(deterministic=False)
    assert torch.backends.cudnn.deterministic is False
    assert not torch.are_deterministic_algorithms_enabled()
    config.set_seed()  # leave the default on for other tests


def test_torch_generator_is_seeded():
    import torch

    a = torch.randperm(10, generator=config.torch_generator())
    b = torch.randperm(10, generator=config.torch_generator())
    assert torch.equal(a, b)


def test_seed_worker_is_repeatable():
    import torch

    torch.manual_seed(7)
    config.seed_worker(0)
    first = (random.random(), np.random.rand())
    torch.manual_seed(7)
    config.seed_worker(0)
    assert (random.random(), np.random.rand()) == first
