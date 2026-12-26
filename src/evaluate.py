"""Task 2: score the saved model once on the locked test split.

In plain words: the test photos are the final exam. The model never saw them
while it was learning (train) or while we picked its best day (val). Now it
looks at each of the 3,534 test photos once and guesses the animal. We count:

- accuracy: how many guesses were right, out of all photos;
- precision for one animal (say Cat): of the photos it *called* Cat, how many
  really were cats ("when it says cat, can I trust it?");
- recall for Cat: of the photos that really *are* cats, how many it found
  ("does it miss cats?");
- F1: one number that is high only when precision and recall are both high;
- macro: the average over the 10 animals, so a rare animal counts as much as
  a common one;
- the confusion matrix: a 10 x 10 table. Row = the true animal, column = the
  guess. The diagonal is right answers; everything else shows which animals
  get mixed up.

This is the only file that may open the test split
(``data.split_indices(..., allow_test=True)``). It runs once: if
results/test_metrics.json already exists it stops, unless ``--force`` is given,
so the test set cannot quietly become a second validation set. Afterwards Task 8
(src/evaluate_agent.py) runs the finished agent on a small sample of these photos
(``sample_test_rows``); nothing is tuned on either result.

Run:  python src/evaluate.py                 (the real, one-time evaluation)
      python src/evaluate.py --limit 100     (quick smoke run; writes smoke_* files)
"""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path

from config import (
    BATCH_SIZE,
    CHECKPOINT_PATH,
    CLASSES,
    EXPERIMENT_LOG,
    NUM_WORKERS,
    RESULTS_DIR,
    SEED,
    set_seed,
)

METRICS_PATH = RESULTS_DIR / "test_metrics.json"
PER_CLASS_PATH = RESULTS_DIR / "test_per_class.csv"
CONFUSION_PATH = RESULTS_DIR / "confusion_matrix.png"
MISTAKES_PATH = RESULTS_DIR / "test_mistakes.csv"
HISTORY_PATH = RESULTS_DIR / "training_history.csv"


# --- Metrics (pure functions, unit tested on tiny fixtures) -------------------


def compute_metrics(y_true, y_pred, classes=CLASSES) -> dict:
    """Accuracy, per-class and macro precision/recall/F1, and the confusion matrix.

    ``y_true`` and ``y_pred`` are class numbers (positions in ``classes``).
    Every class gets a row even if it never appears, and a class that is never
    predicted gets precision 0 instead of an error.
    """
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

    labels = list(range(len(classes)))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    return {
        "images": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(macro[0]),
        "macro_recall": float(macro[1]),
        "macro_f1": float(macro[2]),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(classes)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }


def top_confusions(matrix, classes=CLASSES, n: int = 5) -> list[dict]:
    """The ``n`` most common mix-ups (true animal -> guessed animal), largest first."""
    pairs = [
        {"true": classes[t], "predicted": classes[p], "count": int(matrix[t][p])}
        for t in range(len(classes))
        for p in range(len(classes))
        if t != p and matrix[t][p] > 0
    ]
    return sorted(pairs, key=lambda d: (-d["count"], d["true"], d["predicted"]))[:n]


def score_comparison(history_path: Path, test: dict, epoch: int | None) -> dict | None:
    """Train vs validation vs test numbers for the checkpoint's epoch.

    The train and validation numbers come from the training log
    (results/training_history.csv). Returns ``None`` (with a warning) if that
    file is missing or has no saved-best row for ``epoch``, so numbers from a
    different training run are never mixed in.
    """
    import pandas as pd

    history_path = Path(history_path)
    if epoch is None or not history_path.exists():
        print(f"warning: no train/val comparison ({history_path} or checkpoint epoch missing)")
        return None
    history = pd.read_csv(history_path)
    rows = history.loc[(history["epoch"] == epoch) & history["best"].astype(bool)]
    if rows.empty:
        print(f"warning: {history_path} has no saved-best epoch {epoch}; skipping comparison")
        return None
    best = rows.iloc[-1]
    return {
        "epoch": int(best["epoch"]),
        "train": {"loss": float(best["train_loss"]), "accuracy": float(best["train_accuracy"])},
        "val": {
            "loss": float(best["val_loss"]),
            "accuracy": float(best["val_accuracy"]),
            "macro_f1": float(best["val_macro_f1"]),
        },
        "test": {"loss": test["loss"], "accuracy": test["accuracy"], "macro_f1": test["macro_f1"]},
    }


# --- Plots and files ----------------------------------------------------------


def plot_confusion_matrix(matrix, classes=CLASSES, path: Path = CONFUSION_PATH) -> None:
    """Two panels: raw counts, and each row as a share of that animal's photos."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    counts = np.asarray(matrix)
    rows = counts.sum(axis=1, keepdims=True)
    shares = np.divide(counts, rows, out=np.zeros(counts.shape), where=rows > 0)
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    for ax, values, title, fmt in (
        (axes[0], counts, "Test confusion matrix (counts)", "d"),
        (axes[1], shares, "Normalised by true class (row = 100%)", ".2f"),
    ):
        image = ax.imshow(values, cmap="Blues")
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        ax.set(
            title=title,
            xlabel="predicted animal",
            ylabel="true animal",
            xticks=range(len(classes)),
            yticks=range(len(classes)),
            xticklabels=classes,
            yticklabels=classes,
        )
        ax.tick_params(axis="x", rotation=45)
        threshold = values.max() / 2 if values.max() else 0.5
        for t in range(len(classes)):
            for p in range(len(classes)):
                ax.text(
                    p,
                    t,
                    format(values[t, p], fmt),
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if values[t, p] > threshold else "black",
                )
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def save_per_class(metrics: dict, path: Path = PER_CLASS_PATH) -> None:
    import pandas as pd

    table = pd.DataFrame(metrics["per_class"]).T.rename_axis("class")
    table.loc["macro avg"] = [
        metrics["macro_precision"],
        metrics["macro_recall"],
        metrics["macro_f1"],
        metrics["images"],
    ]
    table["support"] = table["support"].astype(int)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, float_format="%.4f")


def save_mistakes(rows, y_true, y_pred, confidences, path: Path = MISTAKES_PATH) -> None:
    """Every wrong test guess (dataset row, true, predicted, confidence), for later analysis."""
    import pandas as pd

    wrong = [
        {
            "index": int(r),
            "true": CLASSES[t],
            "predicted": CLASSES[p],
            "confidence": round(float(c), 4),
        }
        for r, t, p, c in zip(rows, y_true, y_pred, confidences, strict=True)
        if t != p
    ]
    columns = ["index", "true", "predicted", "confidence"]
    table = pd.DataFrame(wrong, columns=columns).sort_values("confidence", ascending=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, index=False)


def sample_test_rows(split, per_class: int, seed: int = SEED) -> dict[str, list[int]]:
    """A seeded random sample of test rows, ``per_class`` for every animal.

    Used by src/evaluate_agent.py to try the whole agent on test photos. The
    rows are drawn before any photo is looked at, so easy photos cannot be
    hand-picked. Like ``--limit``, it may take at most a tenth of the test split.
    """
    import random

    from data import split_indices

    label_of = dict(zip(split["index"], split["label"], strict=True))
    rows = {name: [] for name in CLASSES}
    for row in split_indices(split, "test", allow_test=True):
        rows[label_of[row]].append(row)
    total = per_class * len(rows)
    if total > sum(len(r) for r in rows.values()) // 10:
        raise ValueError(f"{total} photos is more than a tenth of the test split")
    rng = random.Random(seed)
    return {name: sorted(rng.sample(rows[name], per_class)) for name in CLASSES}


# --- Running the model over the test split ------------------------------------


def make_test_loader(
    split, hf_dataset, batch_size=BATCH_SIZE, limit=None, num_workers=0, image_size=None
):
    """DataLoader over the test rows only, in order, with no augmentation.

    ``limit`` keeps N evenly spaced test rows, for quick smoke runs. It may be
    at most a tenth of the test split, so a "smoke run" cannot be a hidden
    second full evaluation.
    """
    from torch.utils.data import DataLoader

    from data import split_indices
    from model import eval_transform
    from train import AnimalsSubset

    rows = split_indices(split, "test", allow_test=True)  # only allowed in this file
    if limit:
        if limit > max(1, len(rows) // 10):
            raise ValueError(
                f"--limit {limit} is too big: smoke runs may use at most "
                f"{max(1, len(rows) // 10)} of the {len(rows)} test images"
            )
        rows = rows[:: max(1, len(rows) // limit)][:limit]
    label_of = dict(zip(split["index"], split["label"], strict=True))
    transform = eval_transform(image_size) if image_size else eval_transform()
    dataset = AnimalsSubset(hf_dataset, rows, [label_of[r] for r in rows], transform)
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def predict_loader(model, loader, device="cpu") -> dict:
    """Run the model over ``loader`` without learning anything.

    Returns the true and predicted class numbers, the confidence (top softmax
    probability) of every guess and the mean cross-entropy loss.
    """
    import torch
    import torch.nn.functional as F

    model.to(device).eval()
    y_true, y_pred, confidences = [], [], []
    total_loss = 0.0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            total_loss += F.cross_entropy(logits, labels, reduction="sum").item()
            probs = torch.softmax(logits, dim=1)
            conf, pred = probs.max(dim=1)
            y_true.extend(labels.tolist())
            y_pred.extend(pred.tolist())
            confidences.extend(conf.tolist())
    return {
        "y_true": y_true,
        "y_pred": y_pred,
        "confidences": confidences,
        "loss": total_loss / max(1, len(y_true)),
    }


def output_paths(smoke: bool) -> dict[str, Path]:
    """Where a run writes. Smoke runs (``--limit``) get ``smoke_`` files and never
    replace the real results."""
    prefix = "smoke_" if smoke else ""
    paths = {
        "metrics": METRICS_PATH,
        "per_class": PER_CLASS_PATH,
        "confusion": CONFUSION_PATH,
        "mistakes": MISTAKES_PATH,
        "log": EXPERIMENT_LOG,
    }
    return {key: p.with_name(prefix + p.name) for key, p in paths.items()}


def evaluate(
    checkpoint_path: Path = CHECKPOINT_PATH,
    limit: int | None = None,
    device: str | None = None,
    force: bool = False,
    split=None,
    hf_dataset=None,
    paths: dict[str, Path] | None = None,
    history_path: Path = HISTORY_PATH,
) -> dict:
    """Score the checkpoint on the test split and write every result file.

    ``split``, ``hf_dataset`` and ``paths`` are for tests; by default the saved
    split, the real dataset and the results/ files are used.
    """
    from model import load_checkpoint, pick_device

    paths = paths or output_paths(smoke=bool(limit))
    if paths["metrics"].exists() and not force:
        raise FileExistsError(
            f"{paths['metrics']} already exists: the test set has been used. "
            "Re-run only with --force (for example after re-training), never to tune the model."
        )
    set_seed(SEED)
    device = device or pick_device()
    if split is None:
        from data import load_split

        split = load_split()
    if hf_dataset is None:
        from data import load_dataset_split

        hf_dataset = load_dataset_split()

    model, checkpoint = load_checkpoint(checkpoint_path, device=device)
    if tuple(checkpoint["classes"]) != tuple(CLASSES):
        raise ValueError(f"checkpoint classes {checkpoint['classes']} differ from config.CLASSES")
    loader = make_test_loader(
        split,
        hf_dataset,
        limit=limit,
        num_workers=NUM_WORKERS,
        image_size=checkpoint.get("image_size"),
    )
    print(f"device {device}: scoring {len(loader.dataset)} test images")
    started = datetime.now(UTC)
    out = predict_loader(model, loader, device)
    metrics = compute_metrics(out["y_true"], out["y_pred"])
    metrics["loss"] = out["loss"]
    metrics["mean_confidence"] = sum(out["confidences"]) / max(1, len(out["confidences"]))
    metrics["top_confusions"] = top_confusions(metrics["confusion_matrix"])

    record = {
        "run_id": started.strftime("%Y%m%dT%H%M%SZ"),
        "task": "evaluate_test",
        "checkpoint": Path(checkpoint_path).name,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val_macro_f1": checkpoint.get("val_macro_f1"),
        "seed": SEED,
        "limit": limit,
        "device": device,
        "seconds": round((datetime.now(UTC) - started).total_seconds(), 1),
        **metrics,
        "comparison": score_comparison(history_path, metrics, checkpoint.get("epoch")),
    }
    save_per_class(metrics, paths["per_class"])
    plot_confusion_matrix(metrics["confusion_matrix"], path=paths["confusion"])
    save_mistakes(
        loader.dataset.rows, out["y_true"], out["y_pred"], out["confidences"], paths["mistakes"]
    )
    from train import log_experiment

    log_experiment({k: v for k, v in record.items() if k != "confusion_matrix"}, paths["log"])
    # Written last: this file is what the run-once guard looks for, so a run that
    # crashes halfway does not lock the test set without leaving all results.
    paths["metrics"].parent.mkdir(parents=True, exist_ok=True)
    paths["metrics"].write_text(json.dumps(record, indent=2) + "\n")
    print(
        f"test accuracy {metrics['accuracy']:.4f}  "
        f"macro precision {metrics['macro_precision']:.4f}  "
        f"macro recall {metrics['macro_recall']:.4f}  macro F1 {metrics['macro_f1']:.4f}"
    )
    print("saved " + ", ".join(str(p) for p in paths.values()))
    return record


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT_PATH)
    parser.add_argument("--limit", type=int, help="score only N test images (smoke run)")
    parser.add_argument("--device", help="cuda, mps or cpu (default: best available)")
    parser.add_argument(
        "--force", action="store_true", help="overwrite an existing test result (e.g. new model)"
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = parse_args()
    evaluate(args.checkpoint, limit=args.limit, device=args.device, force=args.force)
