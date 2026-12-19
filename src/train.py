"""Task 2: model fine-tuning.

- Set every seed to 42 (Python, NumPy, PyTorch, CUDA).
- Load the saved split (data.load_split) and take images only through
  data.train_val_indices, so the test split is never used here.
- Augment the training split only.
- Fine-tune a pretrained lightweight model (e.g. ResNet18) with a 10-class head.
- Save the best checkpoint by validation metric to models/.
- Save training and validation loss curves to results/training_curves.png.
"""

from config import SEED, set_seed  # noqa: F401  (used once training is written)


def train():
    raise NotImplementedError


if __name__ == "__main__":
    train()
