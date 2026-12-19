"""Task 1 + 2: dataset preparation and model fine-tuning.

- Set every seed to 42 (Python, NumPy, PyTorch, CUDA).
- Load Rapidata/Animals-10 and make a stratified 70/15/15 split (random_state=42).
- Save split information to results/ for reproducibility.
- Augment the training split only.
- Fine-tune a pretrained lightweight model (e.g. ResNet18) with a 10-class head.
- Save the best checkpoint by validation metric to models/.
- Save training and validation loss curves to results/training_curves.png.
"""

SEED = 42


def set_seed(seed: int = SEED) -> None:
    raise NotImplementedError


def make_splits():
    raise NotImplementedError


def train():
    raise NotImplementedError


if __name__ == "__main__":
    train()
