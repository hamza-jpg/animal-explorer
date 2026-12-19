"""Shared settings for every script: the seed, file paths and model settings.

Every script imports from here, so a value is changed in one place only.
Paths and a few runtime settings can be overridden with environment variables
(see .env.example); the seed is fixed at 42 because the assignment requires it.
"""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

# --- Reproducibility --------------------------------------------------------

SEED = 42  # required by the assignment for every random number generator

# --- Paths ------------------------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(ROOT_DIR / ".env")  # optional local overrides; never committed


def _path(env_name: str, default: str) -> Path:
    """Read a path from the environment, relative to the repo root by default."""
    path = Path(os.getenv(env_name, default))
    return path if path.is_absolute() else ROOT_DIR / path


DATA_DIR = _path("DATA_DIR", "data")
KB_DIR = ROOT_DIR / "knowledge_base"
KB_PATH = KB_DIR / "animal_explorer_knowledge_base.jsonl"  # the only ingestion source
MODELS_DIR = ROOT_DIR / "models"
CHECKPOINT_PATH = _path("MODEL_CHECKPOINT", "models/best_model.pt")
RESULTS_DIR = ROOT_DIR / "results"
SPLIT_PATH = RESULTS_DIR / "split.csv"
EXPERIMENT_LOG = RESULTS_DIR / "experiments.jsonl"
SAMPLE_REPORTS_DIR = RESULTS_DIR / "sample_reports"
CHROMA_DIR = _path("CHROMA_DIR", "chroma_db")

# --- Dataset ----------------------------------------------------------------

DATASET_NAME = "Rapidata/Animals-10"
# Pinned Hugging Face commit, so a later upload cannot change which image a
# row number in results/split.csv points to.
DATASET_REVISION = "6f5ed536105b1cc2492e113f34983ee4ef6fb9a5"
CLASSES = (
    "Butterfly",
    "Cat",
    "Chicken",
    "Cow",
    "Dog",
    "Elephant",
    "Horse",
    "Sheep",
    "Spider",
    "Squirrel",
)
NUM_CLASSES = len(CLASSES)
SPLIT_RATIOS = {"train": 0.70, "val": 0.15, "test": 0.15}

# --- Classifier -------------------------------------------------------------

MODEL_NAME = "resnet18"  # torchvision, ImageNet weights
IMAGE_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 8  # within the planned 5-10
LR_HEAD = 1e-3  # AdamW, new classification head
LR_BACKBONE = 1e-4  # AdamW, pretrained layers
WEIGHT_DECAY = 1e-4
SELECTION_METRIC = "val_macro_f1"  # best checkpoint is chosen on validation only
NUM_WORKERS = int(os.getenv("NUM_WORKERS", "2"))

# --- Retrieval and agent ----------------------------------------------------

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHROMA_COLLECTION = os.getenv("CHROMA_COLLECTION", "animal_kb")
TOP_K = int(os.getenv("TOP_K", "5"))
# Picked on the validation split by src/calibrate_threshold.py (results/threshold_val.json).
CONFIDENCE_THRESHOLD = float(os.getenv("CONFIDENCE_THRESHOLD", "0.84"))


def set_seed(seed: int = SEED, deterministic: bool = True) -> None:
    """Seed Python, NumPy and PyTorch (CPU and CUDA) in one call.

    With ``deterministic=True`` PyTorch is also told to prefer repeatable
    algorithms (cuDNN, cuBLAS). Call this at the start of a script, before any
    CUDA work. The same seed does not promise identical results on different
    hardware or library versions, which the README notes.
    """
    random.seed(seed)
    np.random.seed(seed)
    if deterministic:
        # cuBLAS reads this when CUDA starts, so it must be set first.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    import torch  # imported here so light scripts and tests stay fast

    torch.manual_seed(seed)  # also seeds every CUDA device
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic
    torch.use_deterministic_algorithms(deterministic, warn_only=True)


def seed_worker(worker_id: int) -> None:
    """DataLoader ``worker_init_fn`` that gives each worker a repeatable seed."""
    import torch

    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def torch_generator(seed: int = SEED):
    """A seeded ``torch.Generator`` for DataLoader shuffling."""
    import torch

    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator
