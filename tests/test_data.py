"""Checks for the 70/15/15 split in src/data.py, on a tiny fake dataset.

No download happens here: the labels are made up, 40 per class.
"""

import pandas as pd
import pytest

import config
import data

PER_CLASS = 40


@pytest.fixture
def labels():
    return [name for name in config.CLASSES for _ in range(PER_CLASS)]


@pytest.fixture
def split(labels):
    return data.make_splits(labels)


def test_every_image_gets_exactly_one_split(split, labels):
    assert len(split) == len(labels)
    assert split["index"].is_unique
    assert set(split["split"]) == {"train", "val", "test"}


def test_splits_are_disjoint(split):
    groups = [set(data.split_indices(split, name, allow_test=True)) for name in data.SPLIT_NAMES]
    assert not groups[0] & groups[1]
    assert not groups[0] & groups[2]
    assert not groups[1] & groups[2]
    assert len(groups[0] | groups[1] | groups[2]) == len(split)


def test_sizes_are_70_15_15(split):
    shares = split["split"].value_counts(normalize=True)
    assert shares["train"] == pytest.approx(0.70, abs=0.01)
    assert shares["val"] == pytest.approx(0.15, abs=0.01)
    assert shares["test"] == pytest.approx(0.15, abs=0.01)


def test_every_class_is_split_70_15_15(split):
    counts = split.groupby(["label", "split"]).size().unstack()
    assert (counts["train"] == 28).all()
    assert (counts["val"] == 6).all()
    assert (counts["test"] == 6).all()


def test_split_is_stratified_for_unbalanced_classes():
    sizes = [200, 60, 120, 80, 100, 40, 160, 90, 70, 110]
    labels = [name for name, n in zip(config.CLASSES, sizes, strict=True) for _ in range(n)]
    data.check_split(data.make_splits(labels))  # raises if a class share drifts


def test_same_seed_gives_same_split(labels):
    pd.testing.assert_frame_equal(data.make_splits(labels), data.make_splits(labels))


def test_default_seed_is_42(labels):
    pd.testing.assert_frame_equal(data.make_splits(labels), data.make_splits(labels, seed=42))
    assert not data.make_splits(labels).equals(data.make_splits(labels, seed=7))


def test_unknown_label_is_rejected():
    with pytest.raises(ValueError, match="not in config.CLASSES"):
        data.make_splits(["Cat", "Unicorn"])


def test_check_split_catches_an_image_in_two_splits(split):
    broken = pd.concat([split, split.head(1)], ignore_index=True)
    with pytest.raises(ValueError, match="more than one split"):
        data.check_split(broken)


def test_check_split_catches_wrong_sizes(split):
    broken = split.copy()
    broken.loc[broken["split"] == "val", "split"] = "train"
    with pytest.raises(ValueError):
        data.check_split(broken)


def test_check_split_catches_missing_stratification(labels):
    split = data.make_splits(labels)
    # Move all cats out of val and test, and swap in train images of other classes.
    cats = split["label"] == "Cat"
    held_out_cats = split.index[cats & (split["split"] != "train")]
    swap = split.index[~cats & (split["split"] == "train")][: len(held_out_cats)]
    split.loc[swap, "split"] = split.loc[held_out_cats, "split"].to_numpy()
    split.loc[held_out_cats, "split"] = "train"
    with pytest.raises(ValueError, match="not stratified"):
        data.check_split(split)


def test_save_and_load_round_trip(split, tmp_path):
    path = tmp_path / "split.csv"
    data.save_split(split, path, metadata={"revision": "abc"})
    pd.testing.assert_frame_equal(data.load_split(path), split)
    info = path.with_suffix(".json").read_text()
    assert '"seed": 42' in info and '"revision": "abc"' in info


def test_training_never_sees_test_images(split):
    train, val = data.train_val_indices(split)
    test = set(data.split_indices(split, "test", allow_test=True))
    assert not test & set(train)
    assert not test & set(val)
    assert len(train) + len(val) + len(test) == len(split)


def test_test_indices_need_explicit_permission(split):
    with pytest.raises(PermissionError, match="final evaluation only"):
        data.split_indices(split, "test")


def test_training_code_never_asks_for_the_test_split():
    """Only evaluate.py may open the test split."""
    source = (config.ROOT_DIR / "src" / "train.py").read_text()
    assert "allow_test" not in source
    assert '"test"' not in source and "'test'" not in source


def test_check_split_catches_missing_rows(split):
    with pytest.raises(ValueError, match="every dataset row"):
        data.check_split(split.drop(index=3).reset_index(drop=True))


def test_check_split_catches_unknown_labels(split):
    broken = split.copy()
    broken.loc[0, "label"] = "Unicorn"
    with pytest.raises(ValueError, match="not in config.CLASSES"):
        data.check_split(broken)


class FakeClassLabel:
    """Stands in for datasets.ClassLabel: labels stored as numbers."""

    names = ["butterfly", "cat"]

    def int2str(self, values):
        return [self.names[v] for v in values]


class FakeDataset:
    def __init__(self, column, values, feature=None):
        self.features = {"image": object(), column: feature or object()}
        self._column = column
        self._values = values

    def __getitem__(self, name):
        assert name == self._column, "only the label column should be read"
        return self._values


def test_label_names_from_class_label_numbers():
    dataset = FakeDataset("label", [1, 0, 1], FakeClassLabel())
    assert data.label_names(dataset) == ["Cat", "Butterfly", "Cat"]


def test_label_names_from_strings_any_case():
    dataset = FakeDataset("animal", ["Dog", "SHEEP", " spider "])
    assert data.label_names(dataset) == ["Dog", "Sheep", "Spider"]


def test_unknown_dataset_label_is_reported():
    dataset = FakeDataset("animal", ["Dog", "Unicorn"])
    with pytest.raises(ValueError, match="Unicorn"):
        data.label_names(dataset)


def test_missing_label_column_is_reported():
    with pytest.raises(KeyError):
        data.label_column({"image": None})


def test_saved_split_file_follows_the_rules():
    """The committed results/split.csv is checked on every CI run."""
    if not config.SPLIT_PATH.exists():
        pytest.skip("results/split.csv not created yet (run python src/data.py)")
    split = data.load_split()
    assert len(split) == 23554
    assert set(split["label"]) == set(config.CLASSES)


def test_saved_split_is_reproducible_from_seed_42():
    """Re-running the split on the saved labels must give the saved split back."""
    if not config.SPLIT_PATH.exists():
        pytest.skip("results/split.csv not created yet (run python src/data.py)")
    saved = data.load_split()
    pd.testing.assert_frame_equal(data.make_splits(saved["label"].tolist()), saved)
