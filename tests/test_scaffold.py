"""Every module in src/ imports cleanly, so a broken import fails CI early."""

import importlib

import pytest

MODULES = [
    "config",
    "data",
    "train",
    "evaluate",
    "classify",
    "build_vector_db",
    "retrieve",
    "eval_retrieval",
    "calibrate_threshold",
    "agent",
    "main",
]


@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)


def test_train_uses_shared_seed():
    import config
    import train

    assert train.SEED == config.SEED == 42
