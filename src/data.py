"""Task 1: download Rapidata/Animals-10 and make the seeded 70/15/15 split.

In plain words: we shuffle the 23,554 photos with seed 42 and deal them into
three piles. 70% are for learning (train), 15% for picking the best model
(val) and 15% are locked away for the final exam (test). Every pile keeps the
same mix of animals as the whole dataset ("stratified"), and no photo is in two
piles. The piles are written to results/split.csv so anyone gets the same ones.

Run once:  python src/data.py
"""

from __future__ import annotations

import json
from collections.abc import Sequence

import pandas as pd
from sklearn.model_selection import train_test_split

from config import (
    CLASSES,
    DATA_DIR,
    DATASET_NAME,
    DATASET_REVISION,
    SEED,
    SPLIT_PATH,
    SPLIT_RATIOS,
)

SPLIT_NAMES = ("train", "val", "test")
SPLIT_COLUMNS = ["index", "label", "split"]
LABEL_COLUMNS = ("label", "labels", "class", "animal")  # names the label column may have


# --- Splitting (pure functions, unit tested on tiny fixtures) ----------------


def make_splits(labels: Sequence[str], seed: int = SEED) -> pd.DataFrame:
    """Give every row a split name, stratified by label.

    Follows the guidelines' recipe: take 70% for train first, then cut the
    other 30% in half for val and test, stratified both times, with
    ``random_state=seed``. Returns one row per image: index, label, split.
    """
    labels = list(labels)
    unknown = sorted(set(labels) - set(CLASSES))
    if unknown:
        raise ValueError(f"labels not in config.CLASSES: {unknown}")
    indices = list(range(len(labels)))

    rest_share = SPLIT_RATIOS["val"] + SPLIT_RATIOS["test"]
    train_idx, rest_idx = train_test_split(
        indices, test_size=rest_share, stratify=labels, random_state=seed
    )
    rest_labels = [labels[i] for i in rest_idx]
    val_idx, test_idx = train_test_split(
        rest_idx,
        test_size=SPLIT_RATIOS["test"] / rest_share,
        stratify=rest_labels,
        random_state=seed,
    )

    split_of = {i: "train" for i in train_idx}
    split_of.update({i: "val" for i in val_idx})
    split_of.update({i: "test" for i in test_idx})
    return pd.DataFrame(
        {"index": indices, "label": labels, "split": [split_of[i] for i in indices]},
        columns=SPLIT_COLUMNS,
    )


def check_split(split: pd.DataFrame, tolerance: float = 0.01) -> None:
    """Raise ``ValueError`` if a split breaks a rule of the assignment.

    Checks: every row is in exactly one known split, the sizes are 70/15/15,
    and each class keeps its overall share in every split (within
    ``tolerance``, plus one image of rounding for small classes).
    """
    if list(split.columns) != SPLIT_COLUMNS:
        raise ValueError(f"columns must be {SPLIT_COLUMNS}, got {list(split.columns)}")
    if split["index"].duplicated().any():
        raise ValueError("an image appears in more than one split")
    if set(split["index"]) != set(range(len(split))):
        raise ValueError("index must cover every dataset row 0..N-1 exactly once")
    unknown = set(split["label"]) - set(CLASSES)
    if unknown:
        raise ValueError(f"labels not in config.CLASSES: {sorted(unknown)}")
    if not set(split["split"]) <= set(SPLIT_NAMES):
        raise ValueError(f"unknown split names: {set(split['split']) - set(SPLIT_NAMES)}")

    total = len(split)
    for name, share in SPLIT_RATIOS.items():
        size = int((split["split"] == name).sum())
        if abs(size / total - share) > tolerance + 1 / total:
            raise ValueError(f"{name} has {size}/{total} rows, expected about {share:.0%}")

    overall = split["label"].value_counts(normalize=True)
    for name, part in split.groupby("split"):
        shares = part["label"].value_counts(normalize=True).reindex(overall.index, fill_value=0)
        worst = (shares - overall).abs().max()
        if worst > tolerance + 1 / len(part):
            raise ValueError(f"{name} split is not stratified (class share off by {worst:.3f})")


def save_split(split: pd.DataFrame, path=SPLIT_PATH, metadata: dict | None = None) -> None:
    """Write the split CSV, plus a small JSON file describing how it was made."""
    check_split(split)
    path.parent.mkdir(parents=True, exist_ok=True)
    split.to_csv(path, index=False)
    counts = split.groupby(["split", "label"]).size().unstack(fill_value=0).reindex(SPLIT_NAMES)
    info = {
        "dataset": DATASET_NAME,
        "seed": SEED,
        "ratios": SPLIT_RATIOS,
        "sizes": {name: int(counts.loc[name].sum()) for name in SPLIT_NAMES},
        "class_counts": {
            name: {label: int(n) for label, n in counts.loc[name].items()} for name in SPLIT_NAMES
        },
        **(metadata or {}),
    }
    path.with_suffix(".json").write_text(json.dumps(info, indent=2) + "\n")


def load_split(path=SPLIT_PATH) -> pd.DataFrame:
    """Read the saved split and check it before anyone uses it."""
    split = pd.read_csv(path)
    check_split(split)
    return split


def split_indices(split: pd.DataFrame, name: str, *, allow_test: bool = False) -> list[int]:
    """Row numbers of the dataset that belong to one split.

    Asking for ``"test"`` raises unless ``allow_test=True``. Only the final
    evaluation (src/evaluate.py) may pass that, so training and model
    selection cannot pick up test images by accident.
    """
    if name not in SPLIT_NAMES:
        raise ValueError(f"unknown split {name!r}")
    if name == "test" and not allow_test:
        raise PermissionError("the test split is for final evaluation only (allow_test=True)")
    return split.loc[split["split"] == name, "index"].tolist()


def train_val_indices(split: pd.DataFrame) -> tuple[list[int], list[int]]:
    """What training and model selection use: train and val, never test."""
    return split_indices(split, "train"), split_indices(split, "val")


# --- Dataset download (needs internet; not run in CI) ------------------------


def label_column(features) -> str:
    """Find the label column in the dataset's features."""
    for name in LABEL_COLUMNS:
        if name in features:
            return name
    raise KeyError(f"no label column among {list(features)}")


def label_names(dataset) -> list[str]:
    """Class name of every row, in dataset order, matched to config.CLASSES."""
    column = label_column(dataset.features)
    feature = dataset.features[column]
    raw = dataset[column]
    if hasattr(feature, "int2str"):  # a ClassLabel: stored as numbers
        raw = feature.int2str(raw)
    by_lower = {name.lower(): name for name in CLASSES}
    names = [by_lower.get(str(value).strip().lower()) for value in raw]
    if None in names:
        bad = sorted({str(v) for v, n in zip(raw, names, strict=True) if n is None})
        raise ValueError(f"dataset labels not in config.CLASSES: {bad}")
    return names


def load_dataset_split():
    """Download (or reuse the cached) Animals-10 at the pinned revision."""
    from datasets import load_dataset

    return load_dataset(
        DATASET_NAME, split="train", revision=DATASET_REVISION, cache_dir=str(DATA_DIR)
    )


def main() -> None:
    dataset = load_dataset_split()
    split = make_splits(label_names(dataset))
    save_split(split, metadata={"revision": DATASET_REVISION, "rows": len(split)})
    print(split.groupby(["label", "split"]).size().unstack()[list(SPLIT_NAMES)])
    print(f"Saved {len(split)} rows to {SPLIT_PATH}")


if __name__ == "__main__":
    main()
