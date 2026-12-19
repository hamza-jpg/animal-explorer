"""Pick the agent's confidence threshold on the validation split.

In plain words: the classifier says how sure it is (0 to 1). When it is not
sure enough, the agent should say "I'm not sure" instead of writing a report
as if the guess were right. Where do we draw that line? We look at the
validation photos (never the test photos), where we already know the right
answers, and for every possible line we count two things:

- mistakes caught: wrong guesses that fall below the line (good, we flag them);
- right answers flagged: correct guesses that fall below the line (a cost, the
  user gets "not sure" although the model was right).

We pick the line that catches the most mistakes for the fewest flagged right
answers (Youden's J = share of mistakes caught - share of right answers
flagged), but never one that flags more than ``MAX_FLAGGED`` of all photos,
so the agent stays useful. Some mistakes are made with almost 100% confidence
(see results/test_mistakes.csv from Phase 4), so no line can catch them all.

Run:  python src/calibrate_threshold.py          (runs the model on validation, ~1 min)
      python src/calibrate_threshold.py --reuse  (re-picks from results/val_predictions.csv)
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from config import CHECKPOINT_PATH, CLASSES, EXPERIMENT_LOG, RESULTS_DIR, SEED, set_seed

VAL_PREDICTIONS_PATH = RESULTS_DIR / "val_predictions.csv"
THRESHOLD_PATH = RESULTS_DIR / "threshold_val.json"
THRESHOLD_PLOT_PATH = RESULTS_DIR / "threshold_val.png"
CANDIDATES = [round(0.30 + 0.01 * i, 2) for i in range(70)]  # 0.30, 0.31, ..., 0.99
MAX_FLAGGED = 0.05  # flag at most 5% of photos as uncertain


def threshold_table(confidences, correct, candidates=CANDIDATES) -> list[dict]:
    """For every candidate line, what happens to the photos below it.

    A guess is *flagged* (uncertain) when its confidence is below the line.
    """
    n = len(confidences)
    n_wrong = sum(1 for c in correct if not c)
    n_right = n - n_wrong
    rows = []
    for t in candidates:
        flagged = [conf < t for conf in confidences]
        caught = sum(1 for f, c in zip(flagged, correct, strict=True) if f and not c)
        right_flagged = sum(1 for f, c in zip(flagged, correct, strict=True) if f and c)
        kept = n - caught - right_flagged
        kept_right = n_right - right_flagged
        rows.append(
            {
                "threshold": t,
                "flagged_share": (caught + right_flagged) / n if n else 0.0,
                "mistakes_caught": caught,
                "mistakes_caught_share": caught / n_wrong if n_wrong else 0.0,
                "right_flagged": right_flagged,
                "right_flagged_share": right_flagged / n_right if n_right else 0.0,
                "accuracy_when_confident": kept_right / kept if kept else 0.0,
                "youden_j": (caught / n_wrong if n_wrong else 0.0)
                - (right_flagged / n_right if n_right else 0.0),
            }
        )
    return rows


def pick_threshold(table: list[dict], max_flagged: float = MAX_FLAGGED) -> dict:
    """Row with the highest Youden's J among those flagging at most ``max_flagged``.

    Ties go to the lower line (fewer flagged photos).
    """
    allowed = [r for r in table if r["flagged_share"] <= max_flagged]
    if not allowed:
        raise ValueError(f"every candidate flags more than {max_flagged:.0%} of photos")
    best = max(r["youden_j"] for r in allowed)
    return min((r for r in allowed if r["youden_j"] == best), key=lambda r: r["threshold"])


def predict_validation(checkpoint_path: Path = CHECKPOINT_PATH) -> list[dict]:
    """Run the saved model over every validation photo, in order, without augmentation."""
    from torch.utils.data import DataLoader

    from data import load_dataset_split, load_split, train_val_indices
    from evaluate import predict_loader
    from model import eval_transform, load_checkpoint
    from train import AnimalsSubset

    set_seed(SEED)
    split = load_split()
    _, val_rows = train_val_indices(split)  # validation only: test is never opened here
    label_of = dict(zip(split["index"], split["label"], strict=True))
    model, checkpoint = load_checkpoint(Path(checkpoint_path))
    dataset = AnimalsSubset(
        load_dataset_split(),
        val_rows,
        [label_of[r] for r in val_rows],
        eval_transform(checkpoint["image_size"]),
    )
    out = predict_loader(model, DataLoader(dataset, batch_size=64, shuffle=False))
    return [
        {
            "index": row,
            "true": CLASSES[t],
            "predicted": CLASSES[p],
            "confidence": round(conf, 6),
        }
        for row, t, p, conf in zip(
            val_rows, out["y_true"], out["y_pred"], out["confidences"], strict=True
        )
    ]


def save_predictions(rows: list[dict], path: Path = VAL_PREDICTIONS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["index", "true", "predicted", "confidence"])
        writer.writeheader()
        writer.writerows(rows)


def load_predictions(path: Path = VAL_PREDICTIONS_PATH) -> list[dict]:
    with open(path) as f:
        return [{**r, "confidence": float(r["confidence"])} for r in csv.DictReader(f)]


def plot_table(table: list[dict], chosen: float, path: Path = THRESHOLD_PLOT_PATH) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [r["threshold"] for r in table]
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(xs, [r["mistakes_caught_share"] for r in table], label="share of mistakes caught")
    ax.plot(xs, [r["right_flagged_share"] for r in table], label="share of right answers flagged")
    ax.plot(xs, [r["flagged_share"] for r in table], label="share of all photos flagged", ls="--")
    ax.axvline(chosen, color="grey", ls=":", label=f"chosen threshold {chosen:.2f}")
    ax.set_xlabel("confidence threshold (below = uncertain)")
    ax.set_ylabel("share")
    ax.set_title("Confidence threshold on the validation split")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summarise(rows: list[dict], max_flagged: float = MAX_FLAGGED) -> dict:
    confidences = [r["confidence"] for r in rows]
    correct = [r["true"] == r["predicted"] for r in rows]
    table = threshold_table(confidences, correct)
    chosen = pick_threshold(table, max_flagged)
    wrong = sorted((c for c, ok in zip(confidences, correct, strict=True) if not ok), reverse=True)
    return {
        "split": "val",
        "images": len(rows),
        "accuracy": sum(correct) / len(rows),
        "mistakes": len(wrong),
        "mistakes_at_or_above_0.99": sum(1 for c in wrong if c >= 0.99),
        "rule": f"highest Youden's J with at most {max_flagged:.0%} of photos flagged",
        "chosen": chosen,
        "table": table,
    }


def log_run(summary: dict, reused: bool, path: Path = EXPERIMENT_LOG) -> None:
    """Append one line to the experiment log (settings and the chosen line)."""
    from datetime import UTC, datetime

    record = {
        "run_id": datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ"),
        "task": "calibrate_threshold",
        "split": "val",
        "seed": SEED,
        "checkpoint": Path(CHECKPOINT_PATH).name,
        "predictions": "reused results/val_predictions.csv" if reused else "fresh model run",
        "rule": summary["rule"],
        "candidates": [CANDIDATES[0], CANDIDATES[-1], 0.01],
        "images": summary["images"],
        "val_accuracy": summary["accuracy"],
        "chosen": summary["chosen"],
    }
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reuse", action="store_true", help="use saved val_predictions.csv")
    args = parser.parse_args(argv)
    if args.reuse:
        rows = load_predictions()
    else:
        rows = predict_validation()
        save_predictions(rows)
    summary = summarise(rows)
    THRESHOLD_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    plot_table(summary["table"], summary["chosen"]["threshold"])
    c = summary["chosen"]
    log_run(summary, reused=args.reuse)
    print(
        f"threshold {c['threshold']:.2f}: flags {c['flagged_share']:.1%} of photos, "
        f"catches {c['mistakes_caught']}/{summary['mistakes']} mistakes, "
        f"flags {c['right_flagged']} right answers, "
        f"accuracy when confident {c['accuracy_when_confident']:.1%}"
    )


if __name__ == "__main__":
    main()
