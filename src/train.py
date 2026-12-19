"""Task 2: fine-tune ResNet18 on the train split, pick the best epoch on val.

In plain words, one epoch is:
1. Show the model every training photo once (in shuffled batches of 32). After
   each batch it checks how wrong it was (the cross-entropy "loss") and nudges
   its weights to be a bit less wrong next time.
2. Then quiz it on the validation photos, without nudging anything, and score
   it with macro F1 (the F1 score of each animal, averaged, so a rare animal
   counts as much as a common one).
3. If this is the best quiz score so far, save the model to models/best_model.pt.

The test photos are never touched here: images come only through
data.train_val_indices, and a unit test fails if this file asks for the test
split. Every run appends its settings and per-epoch numbers to
results/experiments.jsonl, writes results/training_history.csv and draws
results/training_curves.png.

Run:  python src/train.py            (full run, 8 epochs; a GPU is strongly advised)
      python src/train.py --limit 200 --epochs 1   (quick smoke run on a few images)
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from datetime import UTC, datetime
from pathlib import Path

from config import (
    BATCH_SIZE,
    CHECKPOINT_PATH,
    CLASSES,
    EPOCHS,
    EXPERIMENT_LOG,
    IMAGE_SIZE,
    LR_BACKBONE,
    LR_HEAD,
    MODEL_NAME,
    NUM_WORKERS,
    RESULTS_DIR,
    SEED,
    SELECTION_METRIC,
    WEIGHT_DECAY,
    seed_worker,
    set_seed,
    torch_generator,
)

HISTORY_PATH = RESULTS_DIR / "training_history.csv"
CURVES_PATH = RESULTS_DIR / "training_curves.png"


# --- Dataset wrapper ----------------------------------------------------------


class AnimalsSubset:
    """A torch-style dataset over chosen rows of the Hugging Face dataset.

    ``rows`` are dataset row numbers from results/split.csv. Labels are turned
    into numbers by their position in config.CLASSES.
    """

    def __init__(self, hf_dataset, rows, labels, transform):
        self.data = hf_dataset
        self.rows = list(rows)
        self.labels = [CLASSES.index(label) for label in labels]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        image = self.data[int(self.rows[i])]["image"].convert("RGB")
        return self.transform(image), self.labels[i]


def make_loaders(split, hf_dataset, batch_size=BATCH_SIZE, limit=None, num_workers=NUM_WORKERS):
    """Train and val DataLoaders. Train is shuffled (seeded) and augmented; val is not.

    ``limit`` keeps N evenly spaced rows of each split, for quick smoke runs.
    """
    import torch
    from torch.utils.data import DataLoader

    from data import train_val_indices
    from model import eval_transform, train_transform

    train_rows, val_rows = train_val_indices(split)
    if limit:  # evenly spaced rows, so a small run still sees every class
        train_rows, val_rows = (
            rows[:: max(1, len(rows) // limit)][:limit] for rows in (train_rows, val_rows)
        )
    label_of = dict(zip(split["index"], split["label"], strict=True))

    def subset(rows, transform):
        return AnimalsSubset(hf_dataset, rows, [label_of[r] for r in rows], transform)

    common = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "worker_init_fn": seed_worker,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(
        subset(train_rows, train_transform()), shuffle=True, generator=torch_generator(), **common
    )
    val_loader = DataLoader(subset(val_rows, eval_transform()), shuffle=False, **common)
    return train_loader, val_loader


# --- One pass over the data ---------------------------------------------------


def run_epoch(model, loader, loss_fn, device, optimizer=None) -> dict:
    """One pass over ``loader``. Trains if an optimizer is given, otherwise only scores.

    Returns the mean loss, accuracy and macro F1 for the pass.
    """
    import torch
    from sklearn.metrics import accuracy_score, f1_score

    training = optimizer is not None
    model.train(training)
    total_loss, seen = 0.0, 0
    targets, predictions = [], []
    with torch.set_grad_enabled(training):
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = loss_fn(logits, labels)
            if training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * len(labels)
            seen += len(labels)
            targets.extend(labels.tolist())
            predictions.extend(logits.argmax(dim=1).tolist())
    return {
        "loss": total_loss / seen,
        "accuracy": accuracy_score(targets, predictions),
        "macro_f1": f1_score(
            targets, predictions, average="macro", labels=range(len(CLASSES)), zero_division=0
        ),
    }


def fit(model, train_loader, val_loader, epochs=EPOCHS, device="cpu", checkpoint_path=None):
    """Train for ``epochs`` and keep the epoch with the best validation macro F1.

    Returns ``(history, best)``: one dict of numbers per epoch, and the best
    epoch's dict. The best weights are saved to ``checkpoint_path`` if given.
    """
    import torch.nn as nn

    from model import make_optimizer, save_checkpoint

    model.to(device)
    optimizer = make_optimizer(model)
    loss_fn = nn.CrossEntropyLoss()
    history, best = [], None
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        train_scores = run_epoch(model, train_loader, loss_fn, device, optimizer)
        val_scores = run_epoch(model, val_loader, loss_fn, device)
        row = {
            "epoch": epoch,
            "train_loss": train_scores["loss"],
            "train_accuracy": train_scores["accuracy"],
            "val_loss": val_scores["loss"],
            "val_accuracy": val_scores["accuracy"],
            "val_macro_f1": val_scores["macro_f1"],
            "seconds": round(time.perf_counter() - start, 1),
        }
        improved = best is None or row[SELECTION_METRIC] > best[SELECTION_METRIC]
        row["best"] = improved
        history.append(row)
        if improved:
            best = row
            if checkpoint_path is not None:
                save_checkpoint(
                    model, checkpoint_path, epoch=epoch, val_macro_f1=row["val_macro_f1"]
                )
        print(
            f"epoch {epoch}/{epochs}  train_loss {row['train_loss']:.4f}  "
            f"val_loss {row['val_loss']:.4f}  val_acc {row['val_accuracy']:.4f}  "
            f"val_macro_f1 {row['val_macro_f1']:.4f}  {row['seconds']}s"
            + ("  *best*" if improved else "")
        )
    return history, best


# --- Records: experiment log, history table, loss curves ----------------------


def settings(epochs=EPOCHS, limit=None) -> dict:
    """The knobs of this run, written to the experiment log."""
    return {
        "model": MODEL_NAME,
        "pretrained": "IMAGENET1K_V1",
        "image_size": IMAGE_SIZE,
        "batch_size": BATCH_SIZE,
        "epochs": epochs,
        "optimizer": "AdamW",
        "lr_head": LR_HEAD,
        "lr_backbone": LR_BACKBONE,
        "weight_decay": WEIGHT_DECAY,
        "loss": "cross_entropy",
        "selection_metric": SELECTION_METRIC,
        "seed": SEED,
        "limit": limit,
    }


def environment(device: str) -> dict:
    """Hardware and library versions, so a result can be traced back to where it ran."""
    import torch
    import torchvision

    info = {
        "device": device,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "platform": platform.platform(),
    }
    if device == "cuda":
        info["gpu"] = torch.cuda.get_device_name(0)
    return info


def log_experiment(record: dict, path: Path = EXPERIMENT_LOG) -> None:
    """Append one run as a JSON line, so earlier runs are never overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def save_history(history: list[dict], path: Path = HISTORY_PATH) -> None:
    import pandas as pd

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(path, index=False)


def plot_curves(history: list[dict], path: Path = CURVES_PATH) -> None:
    """Two panels: train/val loss per epoch, and val accuracy / macro F1 per epoch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    epochs = [row["epoch"] for row in history]
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.plot(epochs, [r["train_loss"] for r in history], marker="o", label="train")
    left.plot(epochs, [r["val_loss"] for r in history], marker="o", label="validation")
    left.set(title="Cross-entropy loss", xlabel="epoch", ylabel="loss")
    left.legend()
    right.plot(epochs, [r["val_accuracy"] for r in history], marker="o", label="val accuracy")
    right.plot(epochs, [r["val_macro_f1"] for r in history], marker="o", label="val macro F1")
    right.set(title="Validation scores", xlabel="epoch", ylim=(0, 1))
    right.legend()
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --- Entry point --------------------------------------------------------------


def train(epochs: int = EPOCHS, limit: int | None = None, device: str | None = None) -> dict:
    """Full training run on Animals-10. Returns the experiment record."""
    from data import load_dataset_split, load_split
    from model import build_model, pick_device

    set_seed(SEED)
    device = device or pick_device()
    split = load_split()
    train_loader, val_loader = make_loaders(split, load_dataset_split(), limit=limit)
    print(
        f"device {device}: {len(train_loader.dataset)} train / "
        f"{len(val_loader.dataset)} val images, {epochs} epochs"
    )

    started = datetime.now(UTC)
    history, best = fit(
        build_model(pretrained=True),
        train_loader,
        val_loader,
        epochs=epochs,
        device=device,
        checkpoint_path=CHECKPOINT_PATH,
    )
    record = {
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"),
        "task": "train_classifier",
        "settings": settings(epochs, limit),
        "environment": environment(device),
        "train_images": len(train_loader.dataset),
        "val_images": len(val_loader.dataset),
        "history": history,
        "best_epoch": best["epoch"],
        "best_val_macro_f1": best["val_macro_f1"],
        "best_val_accuracy": best["val_accuracy"],
        "checkpoint": str(CHECKPOINT_PATH.name),
        "minutes": round((datetime.now(UTC) - started).total_seconds() / 60, 1),
    }
    log_experiment(record)
    save_history(history)
    plot_curves(history)
    print(f"best epoch {best['epoch']}: val macro F1 {best['val_macro_f1']:.4f}")
    print(
        f"saved {CHECKPOINT_PATH}, {HISTORY_PATH.name}, {CURVES_PATH.name}, {EXPERIMENT_LOG.name}"
    )
    return record


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--limit", type=int, help="use only N train and N val images (smoke run)")
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    train(epochs=args.epochs, limit=args.limit, device=args.device)
