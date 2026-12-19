"""Checks for the shared settings in src/config.py."""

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


def test_paths_live_inside_the_repo():
    for path in (config.DATA_DIR, config.RESULTS_DIR, config.MODELS_DIR, config.CHROMA_DIR):
        assert config.ROOT_DIR in path.parents


def test_knowledge_base_jsonl_exists():
    assert config.KB_PATH.is_file()


def test_model_settings_match_the_plan():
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


def test_torch_generator_is_seeded():
    import torch

    a = torch.randperm(10, generator=config.torch_generator())
    b = torch.randperm(10, generator=config.torch_generator())
    assert torch.equal(a, b)
