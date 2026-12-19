"""Checks for training (src/train.py, src/model.py) and inference (src/classify.py).

Nothing is downloaded and no real training happens: the model starts from
random weights (pretrained=False) and learns for two epochs on a few made-up
tiny images, which takes seconds on a CPU.
"""

import json

import pytest

torch = pytest.importorskip("torch")
Image = pytest.importorskip("PIL.Image")

from torch.utils.data import DataLoader, TensorDataset  # noqa: E402

import classify  # noqa: E402
import config  # noqa: E402
import data  # noqa: E402
import model as model_lib  # noqa: E402
import train  # noqa: E402


@pytest.fixture(autouse=True)
def seeded():
    config.set_seed(42)
    classify.load_model.cache_clear()


@pytest.fixture
def tiny_loaders():
    """20 train and 10 val random 32x32 'images' with labels 0-9."""
    gen = torch.Generator().manual_seed(42)

    def loader(n):
        images = torch.randn(n, 3, 32, 32, generator=gen)
        labels = torch.arange(n) % config.NUM_CLASSES
        return DataLoader(TensorDataset(images, labels), batch_size=8)

    return loader(20), loader(10)


class FakeHFDataset:
    """Stands in for the Hugging Face dataset and fails if a test row is read."""

    def __init__(self, split):
        self.forbidden = set(data.split_indices(split, "test", allow_test=True))
        self.read = []

    def __getitem__(self, row):
        assert row not in self.forbidden, f"row {row} belongs to the test split"
        self.read.append(row)
        return {"image": Image.new("RGB", (50, 40), color=(row % 255, 80, 160))}


@pytest.fixture
def split():
    return data.make_splits([name for name in config.CLASSES for _ in range(20)])


# --- model.py -----------------------------------------------------------------


def test_model_has_ten_outputs():
    net = model_lib.build_model(pretrained=False)
    assert net.fc.out_features == config.NUM_CLASSES
    assert net(torch.randn(2, 3, 64, 64)).shape == (2, config.NUM_CLASSES)


def test_optimizer_uses_two_learning_rates():
    net = model_lib.build_model(pretrained=False)
    opt = model_lib.make_optimizer(net)
    assert isinstance(opt, torch.optim.AdamW)
    lrs = {group["name"]: group["lr"] for group in opt.param_groups}
    assert lrs == {"backbone": config.LR_BACKBONE, "head": config.LR_HEAD}
    n_params = sum(len(g["params"]) for g in opt.param_groups)
    assert n_params == len(list(net.parameters()))  # every weight is trained, none twice


def test_eval_transform_is_repeatable_and_train_transform_is_random():
    image = Image.new("RGB", (300, 260))
    image.putdata([(i % 256, (i * 7) % 256, (i * 13) % 256) for i in range(300 * 260)])
    ev = model_lib.eval_transform()
    assert ev(image).shape == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert torch.equal(ev(image), ev(image))
    tr = model_lib.train_transform()
    assert tr(image).shape == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)
    assert not torch.equal(tr(image), tr(image))


# --- data loading -------------------------------------------------------------


def test_loaders_read_only_train_and_val_rows(split):
    fake = FakeHFDataset(split)
    train_loader, val_loader = train.make_loaders(split, fake, batch_size=16, num_workers=0)
    train_rows, val_rows = data.train_val_indices(split)
    assert len(train_loader.dataset) == len(train_rows)
    assert len(val_loader.dataset) == len(val_rows)
    for loader in (train_loader, val_loader):
        images, labels = next(iter(loader))
        assert images.shape[1:] == (3, config.IMAGE_SIZE, config.IMAGE_SIZE)
        assert labels.max() < config.NUM_CLASSES
    assert fake.read and not set(fake.read) & fake.forbidden


def test_subset_labels_follow_config_class_order(split):
    fake = FakeHFDataset(split)
    rows = data.train_val_indices(split)[0][::50]
    labels = split.set_index("index").loc[rows, "label"].tolist()
    subset = train.AnimalsSubset(fake, rows, labels, model_lib.eval_transform())
    assert [subset[i][1] for i in range(len(rows))] == [config.CLASSES.index(x) for x in labels]


def test_limit_keeps_a_spread_of_rows(split):
    train_loader, val_loader = train.make_loaders(
        split, FakeHFDataset(split), limit=20, num_workers=0
    )
    assert len(train_loader.dataset) == 20 and len(val_loader.dataset) == 20
    assert len(set(train_loader.dataset.labels)) > 5  # not just the first class


# --- training loop ------------------------------------------------------------


def test_fit_keeps_best_epoch_by_val_macro_f1(tiny_loaders, tmp_path):
    ckpt = tmp_path / "best.pt"
    net = model_lib.build_model(pretrained=False)
    history, best = train.fit(net, *tiny_loaders, epochs=3, checkpoint_path=ckpt)

    assert [row["epoch"] for row in history] == [1, 2, 3]
    assert best["val_macro_f1"] == max(row["val_macro_f1"] for row in history)
    assert history[best["epoch"] - 1] is best and best["best"]
    for row in history:
        assert row["train_loss"] > 0 and row["val_loss"] > 0
        assert 0 <= row["val_macro_f1"] <= 1

    saved = torch.load(ckpt, weights_only=True)
    assert saved["epoch"] == best["epoch"]
    assert saved["val_macro_f1"] == pytest.approx(best["val_macro_f1"])
    assert saved["classes"] == list(config.CLASSES)


def test_training_lowers_the_training_loss(tiny_loaders):
    net = model_lib.build_model(pretrained=False)
    history, _ = train.fit(net, tiny_loaders[0], tiny_loaders[0], epochs=4)
    assert history[-1]["train_loss"] < history[0]["train_loss"]


def test_run_epoch_without_optimizer_changes_no_weights(tiny_loaders):
    net = model_lib.build_model(pretrained=False)
    before = {k: v.clone() for k, v in net.state_dict().items() if v.dtype.is_floating_point}
    train.run_epoch(net, tiny_loaders[1], torch.nn.CrossEntropyLoss(), "cpu")
    net.eval()
    after = net.state_dict()
    for name in ("fc.weight", "conv1.weight", "layer4.1.conv2.weight"):
        assert torch.equal(before[name], after[name])


# --- records ------------------------------------------------------------------


def test_experiment_log_appends_runs(tmp_path):
    path = tmp_path / "experiments.jsonl"
    train.log_experiment({"run_id": "a", "settings": train.settings()}, path)
    train.log_experiment({"run_id": "b"}, path)
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [line["run_id"] for line in lines] == ["a", "b"]
    s = lines[0]["settings"]
    assert s["seed"] == 42 and s["model"] == "resnet18" and s["batch_size"] == 32
    assert s["selection_metric"] == "val_macro_f1"


def test_history_and_curves_are_written(tmp_path):
    history = [
        {
            "epoch": e,
            "train_loss": 1 / e,
            "val_loss": 1.2 / e,
            "val_accuracy": 0.5,
            "val_macro_f1": 0.4,
        }
        for e in (1, 2)
    ]
    train.save_history(history, tmp_path / "h.csv")
    train.plot_curves(history, tmp_path / "c.png")
    assert (tmp_path / "h.csv").read_text().startswith("epoch,train_loss")
    assert (tmp_path / "c.png").stat().st_size > 1000


# --- inference ----------------------------------------------------------------


@pytest.fixture
def checkpoint(tmp_path):
    path = tmp_path / "best_model.pt"
    model_lib.save_checkpoint(model_lib.build_model(pretrained=False), path, epoch=1)
    return path


def test_predict_returns_a_class_and_confidence(checkpoint, tmp_path):
    image_path = tmp_path / "cat.jpg"
    Image.new("RGB", (120, 90), color=(200, 120, 40)).save(image_path)
    label, confidence = classify.predict(image_path, checkpoint_path=str(checkpoint))
    assert label in config.CLASSES
    assert 0.0 <= confidence <= 1.0
    probs = classify.predict_proba(image_path, checkpoint_path=str(checkpoint))
    assert sum(probs.values()) == pytest.approx(1.0, abs=1e-5)
    assert probs[label] == pytest.approx(confidence) and confidence == max(probs.values())


def test_predict_accepts_a_pil_image_and_is_repeatable(checkpoint):
    image = Image.new("L", (64, 64), color=128)  # greyscale is converted to RGB
    first = classify.predict(image, checkpoint_path=str(checkpoint))
    assert classify.predict(image, checkpoint_path=str(checkpoint)) == first


def test_saved_and_loaded_models_agree(tmp_path):
    net = model_lib.build_model(pretrained=False).eval()
    path = tmp_path / "m.pt"
    model_lib.save_checkpoint(net, path)
    loaded, info = model_lib.load_checkpoint(path)
    x = torch.randn(1, 3, 64, 64)
    assert torch.allclose(net(x), loaded(x))
    assert info["image_size"] == config.IMAGE_SIZE


def test_missing_checkpoint_gives_a_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="python src/train.py"):
        classify.predict(Image.new("RGB", (8, 8)), checkpoint_path=str(tmp_path / "none.pt"))


# --- review follow-ups: reproducibility, best weights, resume, smoke files -----


def _first_batch(split):
    config.set_seed(42)
    train_loader, _ = train.make_loaders(split, FakeHFDataset(split), batch_size=8, num_workers=0)
    return next(iter(train_loader))


def test_train_loader_is_repeatable_with_seed_42(split):
    images_a, labels_a = _first_batch(split)
    images_b, labels_b = _first_batch(split)
    assert torch.equal(labels_a, labels_b)
    assert torch.equal(images_a, images_b)


def test_val_loader_is_in_order_and_uses_eval_transform(split):
    _, val_loader = train.make_loaders(split, FakeHFDataset(split), num_workers=0)
    _, val_rows = data.train_val_indices(split)
    assert val_loader.dataset.rows == val_rows
    names = [type(t).__name__ for t in val_loader.dataset.transform.transforms]
    assert not any(n.startswith("Random") or n == "ColorJitter" for n in names)
    assert len(val_loader) and not isinstance(val_loader.sampler, torch.utils.data.RandomSampler)


def test_saved_weights_are_the_best_epochs(tiny_loaders, tmp_path):
    ckpt = tmp_path / "best.pt"
    _, best = train.fit(
        model_lib.build_model(pretrained=False), *tiny_loaders, epochs=3, checkpoint_path=ckpt
    )
    loaded, _ = model_lib.load_checkpoint(ckpt)
    rescored = train.run_epoch(loaded, tiny_loaders[1], torch.nn.CrossEntropyLoss(), "cpu")
    assert rescored["macro_f1"] == pytest.approx(best["val_macro_f1"])
    assert rescored["loss"] == pytest.approx(best["val_loss"], rel=1e-4)


def test_resume_continues_where_it_stopped(tiny_loaders, tmp_path):
    ckpt = tmp_path / "best.pt"
    first, _ = train.fit(
        model_lib.build_model(pretrained=False), *tiny_loaders, epochs=2, checkpoint_path=ckpt
    )
    assert train.last_path(ckpt).exists()
    history, best = train.fit(
        model_lib.build_model(pretrained=False),
        *tiny_loaders,
        epochs=4,
        checkpoint_path=ckpt,
        resume=True,
    )
    assert [r["epoch"] for r in history] == [1, 2, 3, 4]
    assert history[:2] == first  # the earlier epochs are kept, not re-run
    assert best["val_macro_f1"] == max(r["val_macro_f1"] for r in history)


def test_resume_without_a_saved_run_fails_clearly(tiny_loaders, tmp_path):
    with pytest.raises(FileNotFoundError, match="nothing to resume"):
        train.fit(
            model_lib.build_model(pretrained=False),
            *tiny_loaders,
            epochs=1,
            checkpoint_path=tmp_path / "best.pt",
            resume=True,
        )


def test_smoke_runs_never_overwrite_real_outputs():
    real, smoke = train.output_paths(smoke=False), train.output_paths(smoke=True)
    assert real["checkpoint"] == config.CHECKPOINT_PATH
    assert real["log"] == config.EXPERIMENT_LOG
    for key in real:
        assert smoke[key] != real[key] and smoke[key].name.startswith("smoke_")


def test_zero_epochs_is_rejected():
    with pytest.raises(ValueError, match="at least 1"):
        train.train(epochs=0)


def test_settings_record_workers_and_determinism():
    s = train.settings()
    assert s["num_workers"] == config.NUM_WORKERS and s["deterministic"] is True
