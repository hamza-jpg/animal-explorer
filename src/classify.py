"""Inference: load the best checkpoint and classify one image."""


def load_model(checkpoint_path: str):
    raise NotImplementedError


def predict(image_path: str) -> tuple[str, float]:
    """Return (predicted_class, confidence)."""
    raise NotImplementedError
