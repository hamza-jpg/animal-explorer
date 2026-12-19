"""Inference: load the best checkpoint and classify one image.

In plain words: give it a photo, it says which of the 10 animals it thinks it
is and how sure it is (a number from 0 to 1). The "sureness" is the softmax
probability of the top class: the model's 10 scores are turned into 10 shares
that add up to 1, and we report the biggest share.

    from classify import predict
    predict("my_cat.jpg")        # -> ("Cat", 0.97)

The agent later uses the confidence to decide whether a prediction is
uncertain (config.CONFIDENCE_THRESHOLD).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from config import CHECKPOINT_PATH


@lru_cache(maxsize=2)
def load_model(checkpoint_path: str = str(CHECKPOINT_PATH), device: str = "cpu"):
    """Load a checkpoint once and reuse it. Returns ``(model, classes, transform)``."""
    from model import eval_transform, load_checkpoint

    path = Path(checkpoint_path)
    if not path.exists():
        raise FileNotFoundError(
            f"no checkpoint at {path}. Train one with `python src/train.py`, or put "
            "best_model.pt in models/ (see README, 'Training')."
        )
    model, checkpoint = load_checkpoint(path, device=device)
    return model, tuple(checkpoint["classes"]), eval_transform(checkpoint["image_size"])


def _open_image(image):
    from PIL import Image

    if isinstance(image, Image.Image):
        return image.convert("RGB")
    with Image.open(image) as img:
        return img.convert("RGB")


def predict_proba(image, checkpoint_path: str = str(CHECKPOINT_PATH)) -> dict[str, float]:
    """Probability of every class for one image (a path or a PIL image)."""
    import torch

    model, classes, transform = load_model(str(checkpoint_path))
    batch = transform(_open_image(image)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(batch), dim=1)[0]
    return {name: float(p) for name, p in zip(classes, probs, strict=True)}


def predict(image, checkpoint_path: str = str(CHECKPOINT_PATH)) -> tuple[str, float]:
    """Return ``(predicted_class, confidence)`` for one image (a path or a PIL image)."""
    probs = predict_proba(image, checkpoint_path)
    label = max(probs, key=probs.get)
    return label, probs[label]


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        sys.exit("usage: python src/classify.py path/to/image.jpg")
    name, confidence = predict(sys.argv[1])
    print(f"{name} ({confidence:.1%} sure)")
