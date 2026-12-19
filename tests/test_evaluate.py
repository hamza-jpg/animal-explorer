"""Checks for the test-split evaluation (src/evaluate.py).

The metric functions are checked against numbers worked out by hand on a few
made-up labels. The full ``evaluate()`` run uses a random-weight model and a
fake dataset of tiny images that fails if anything but a test row is read.
"""

import json

import pytest

import config
import data
import evaluate

CLASSES = ("A", "B", "C")


# --- metrics on hand-checked labels (no torch needed) -------------------------


def test_metrics_match_a_hand_worked_example():
    # true:  A A A B B C ; predicted: A A B B C C
    metrics = evaluate.compute_metrics([0, 0, 0, 1, 1, 2], [0, 0, 1, 1, 2, 2], CLASSES)
    assert metrics["images"] == 6
    assert metrics["accuracy"] == pytest.approx(4 / 6)
    a, b, c = (metrics["per_class"][k] for k in CLASSES)
    # A: called A twice, both right (P=1); 2 of 3 real A found (R=2/3)
    assert (a["precision"], a["recall"]) == (pytest.approx(1.0), pytest.approx(2 / 3))
    # B: called B twice, one right (P=1/2); 1 of 2 real B found (R=1/2)
    assert (b["precision"], b["recall"], b["f1"]) == (0.5, 0.5, 0.5)
    # C: called C twice, one right (P=1/2); the only real C found (R=1)
    assert (c["precision"], c["recall"]) == (0.5, 1.0)
    assert c["f1"] == pytest.approx(2 / 3)
    assert metrics["macro_precision"] == pytest.approx((1 + 0.5 + 0.5) / 3)
    assert metrics["macro_recall"] == pytest.approx((2 / 3 + 0.5 + 1) / 3)
    assert metrics["macro_f1"] == pytest.approx((0.8 + 0.5 + 2 / 3) / 3)
    assert [a["support"], b["support"], c["support"]] == [3, 2, 1]
    assert metrics["confusion_matrix"] == [[2, 1, 0], [0, 1, 1], [0, 0, 1]]


def test_a_class_never_predicted_or_never_seen_gets_zeros_not_errors():
    metrics = evaluate.compute_metrics([0, 0, 1], [0, 0, 0], CLASSES)
    assert metrics["per_class"]["B"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 1}
    assert metrics["per_class"]["C"]["support"] == 0
    assert len(metrics["confusion_matrix"]) == 3  # every class has a row


def test_perfect_predictions_score_one():
    labels = [0, 1, 2, 2]
    metrics = evaluate.compute_metrics(labels, labels, CLASSES)
    assert metrics["accuracy"] == metrics["macro_f1"] == 1.0


def test_top_confusions_are_largest_first_and_skip_the_diagonal():
    matrix = [[9, 3, 0], [1, 9, 5], [0, 0, 9]]
    top = evaluate.top_confusions(matrix, CLASSES, n=2)
    assert top == [
        {"true": "B", "predicted": "C", "count": 5},
        {"true": "A", "predicted": "B", "count": 3},
    ]


def test_score_comparison_uses_the_saved_epoch(tmp_path):
    history = tmp_path / "history.csv"
    history.write_text(
        "epoch,train_loss,train_accuracy,val_loss,val_accuracy,val_macro_f1,seconds,best\n"
        "1,0.5,0.80,0.4,0.85,0.84,1,True\n"
        "2,0.3,0.90,0.3,0.88,0.87,1,True\n"
        "3,0.2,0.95,0.5,0.86,0.85,1,False\n"
    )
    test = {"loss": 0.35, "accuracy": 0.87, "macro_f1": 0.86}
    comparison = evaluate.score_comparison(history, test, epoch=2)
    assert comparison["epoch"] == 2  # the checkpoint's epoch, not the last row
    assert comparison["train"]["accuracy"] == 0.90 and comparison["val"]["macro_f1"] == 0.87
    assert comparison["test"] == test
    assert evaluate.score_comparison(history, test, epoch=1)["epoch"] == 1


def test_score_comparison_refuses_a_log_from_another_run(tmp_path):
    history = tmp_path / "history.csv"
    history.write_text(
        "epoch,train_loss,train_accuracy,val_loss,val_accuracy,val_macro_f1,seconds,best\n"
        "1,0.5,0.80,0.4,0.85,0.84,1,True\n"
        "2,0.3,0.90,0.5,0.80,0.80,1,False\n"
    )
    test = {"loss": 0.35, "accuracy": 0.87, "macro_f1": 0.86}
    assert evaluate.score_comparison(history, test, epoch=2) is None  # epoch 2 was not saved
    assert evaluate.score_comparison(history, test, epoch=7) is None  # not in this log
    assert evaluate.score_comparison(history, test, epoch=None) is None
    assert evaluate.score_comparison(tmp_path / "missing.csv", test, epoch=1) is None


def test_confusion_matrix_and_tables_are_written(tmp_path):
    metrics = evaluate.compute_metrics([0, 1, 2, 2], [0, 2, 2, 2], CLASSES)
    png = tmp_path / "cm.png"
    evaluate.plot_confusion_matrix(metrics["confusion_matrix"], CLASSES, png)
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    evaluate.plot_confusion_matrix([[0, 0, 0]] * 3, CLASSES, tmp_path / "empty.png")  # no crash


def test_smoke_runs_never_overwrite_real_results():
    real, smoke = evaluate.output_paths(smoke=False), evaluate.output_paths(smoke=True)
    assert real["confusion"] == config.RESULTS_DIR / "confusion_matrix.png"
    assert real["log"] == config.EXPERIMENT_LOG
    for key in real:
        assert smoke[key] != real[key] and smoke[key].name.startswith("smoke_")


def test_only_evaluate_py_unlocks_the_test_split():
    """The test split stays locked everywhere except the final evaluation."""
    for path in (config.ROOT_DIR / "src").glob("*.py"):
        if path.name in {"evaluate.py", "data.py"}:  # data.py defines the lock itself
            continue
        assert "allow_test" not in path.read_text(), f"{path.name} unlocks the test split"


# --- full run with a tiny random model (needs torch) --------------------------


@pytest.fixture
def split():
    return data.make_splits([name for name in config.CLASSES for _ in range(20)])


@pytest.fixture
def fake_dataset(split):
    pytest.importorskip("torch")
    from PIL import Image

    class TestOnlyDataset:
        """Stands in for the Hugging Face dataset; fails if a non-test row is read."""

        def __init__(self):
            self.allowed = set(data.split_indices(split, "test", allow_test=True))
            self.read = []

        def __getitem__(self, row):
            assert row in self.allowed, f"row {row} is not a test row"
            self.read.append(row)
            return {"image": Image.new("RGB", (40, 30), color=(row % 255, 90, 30))}

    return TestOnlyDataset()


@pytest.fixture
def checkpoint(tmp_path):
    pytest.importorskip("torch")
    import model as model_lib

    config.set_seed(42)
    path = tmp_path / "best_model.pt"
    model_lib.save_checkpoint(
        model_lib.build_model(pretrained=False), path, epoch=3, val_macro_f1=0.5
    )
    return path


def _paths(tmp_path):
    return {key: tmp_path / p.name for key, p in evaluate.output_paths(smoke=False).items()}


def test_test_loader_reads_every_test_row_in_order_and_nothing_else(split, fake_dataset):
    loader = evaluate.make_test_loader(split, fake_dataset, batch_size=8)
    test_rows = data.split_indices(split, "test", allow_test=True)
    assert loader.dataset.rows == test_rows
    seen = sum(len(labels) for _, labels in loader)
    assert seen == len(test_rows) == 30
    assert fake_dataset.read == test_rows
    names = [type(t).__name__ for t in loader.dataset.transform.transforms]
    assert not any(n.startswith("Random") or n == "ColorJitter" for n in names)


def test_smoke_limit_cannot_cover_the_whole_test_split(split, fake_dataset):
    assert len(evaluate.make_test_loader(split, fake_dataset, limit=3).dataset) == 3
    with pytest.raises(ValueError, match="too big"):
        evaluate.make_test_loader(split, fake_dataset, limit=4)  # 30 test rows -> max 3


def test_a_crash_before_the_end_does_not_lock_the_test_set(
    split, fake_dataset, checkpoint, tmp_path, monkeypatch
):
    paths = _paths(tmp_path)
    kwargs = {"device": "cpu", "split": split, "hf_dataset": fake_dataset, "paths": paths}

    def broken_plot(*args, **kwargs):
        raise RuntimeError("disk full")

    monkeypatch.setattr(evaluate, "plot_confusion_matrix", broken_plot)
    with pytest.raises(RuntimeError):
        evaluate.evaluate(checkpoint, **kwargs)
    assert not paths["metrics"].exists()
    monkeypatch.undo()
    assert evaluate.evaluate(checkpoint, **kwargs)["images"] == 30  # no --force needed


def test_evaluate_writes_every_result_and_logs_the_run(split, fake_dataset, checkpoint, tmp_path):
    paths = _paths(tmp_path)
    record = evaluate.evaluate(
        checkpoint, device="cpu", split=split, hf_dataset=fake_dataset, paths=paths
    )
    assert record["images"] == 30 and record["checkpoint_epoch"] == 3
    assert 0.0 <= record["accuracy"] <= 1.0 and record["loss"] > 0
    cm = record["confusion_matrix"]
    assert sum(map(sum, cm)) == 30
    assert [sum(row) for row in cm] == [3] * config.NUM_CLASSES  # 3 test images per class
    assert sum(cm[i][i] for i in range(10)) / 30 == pytest.approx(record["accuracy"])
    saved = json.loads(paths["metrics"].read_text())
    assert saved["macro_f1"] == pytest.approx(record["macro_f1"])
    assert paths["confusion"].exists() and paths["per_class"].exists()
    mistakes = paths["mistakes"].read_text().splitlines()
    assert len(mistakes) - 1 == 30 - sum(cm[i][i] for i in range(10))
    log = [json.loads(line) for line in paths["log"].read_text().splitlines()]
    assert log[-1]["task"] == "evaluate_test" and log[-1]["seed"] == 42


def test_evaluate_runs_only_once_unless_forced(split, fake_dataset, checkpoint, tmp_path):
    paths = _paths(tmp_path)
    kwargs = {"device": "cpu", "split": split, "hf_dataset": fake_dataset, "paths": paths}
    first = evaluate.evaluate(checkpoint, **kwargs)
    with pytest.raises(FileExistsError, match="already exists"):
        evaluate.evaluate(checkpoint, **kwargs)
    again = evaluate.evaluate(checkpoint, force=True, **kwargs)
    assert again["confusion_matrix"] == first["confusion_matrix"]  # same model, same answer
    assert len(paths["log"].read_text().splitlines()) == 2


def test_evaluate_matches_classify_predict(split, fake_dataset, checkpoint, tmp_path):
    """Batch evaluation and single-image inference give the same answer."""
    import classify

    classify.load_model.cache_clear()
    loader = evaluate.make_test_loader(split, fake_dataset, batch_size=4)
    import model as model_lib

    net, _ = model_lib.load_checkpoint(checkpoint)
    out = evaluate.predict_loader(net, loader)
    row = loader.dataset.rows[0]
    label, confidence = classify.predict(
        fake_dataset[row]["image"], checkpoint_path=str(checkpoint)
    )
    assert label == config.CLASSES[out["y_pred"][0]]
    assert confidence == pytest.approx(out["confidences"][0], abs=1e-5)
