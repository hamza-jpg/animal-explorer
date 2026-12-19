"""The classifier itself: ResNet18 with a new 10-class head, its image
transforms, and saving/loading checkpoints.

In plain words: ResNet18 is a picture-reading network that already learned to
recognise 1,000 everyday things from ImageNet. We keep everything it learned
("the backbone") and swap its last layer ("the head") for a new one with 10
outputs, one per animal. Training then nudges the backbone gently and teaches
the new head fast.

train.py and classify.py both import from here, so training and inference
always resize and normalise images the same way.
"""

from __future__ import annotations

from pathlib import Path

from config import (
    CLASSES,
    IMAGE_SIZE,
    LR_BACKBONE,
    LR_HEAD,
    MODEL_NAME,
    NUM_CLASSES,
    WEIGHT_DECAY,
)

# ImageNet colour statistics: the pretrained backbone expects images scaled this way.
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def build_model(num_classes: int = NUM_CLASSES, pretrained: bool = True):
    """ResNet18 with its 1000-class layer replaced by a ``num_classes`` layer.

    ``pretrained=True`` downloads the torchvision ImageNet weights (once, then
    cached). Tests pass ``pretrained=False`` so nothing is downloaded.
    """
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def make_optimizer(model, lr_head: float = LR_HEAD, lr_backbone: float = LR_BACKBONE):
    """AdamW with two learning rates: fast for the new head, slow for the backbone."""
    import torch

    head = list(model.fc.parameters())
    head_ids = {id(p) for p in head}
    backbone = [p for p in model.parameters() if id(p) not in head_ids]
    return torch.optim.AdamW(
        [
            {"params": backbone, "lr": lr_backbone, "name": "backbone"},
            {"params": head, "lr": lr_head, "name": "head"},
        ],
        weight_decay=WEIGHT_DECAY,
    )


def train_transform(image_size: int = IMAGE_SIZE):
    """Augmentation for the training split only: random crops, flips, light colour changes.

    Each epoch the model sees a slightly different version of every photo,
    which helps it learn "cat" rather than memorise one exact picture.
    """
    from torchvision import transforms as T

    return T.Compose(
        [
            T.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            T.RandomHorizontalFlip(),
            T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def eval_transform(image_size: int = IMAGE_SIZE):
    """No randomness: resize, centre crop, normalise. Used for validation and inference."""
    from torchvision import transforms as T

    return T.Compose(
        [
            T.Resize(int(image_size * 256 / 224)),
            T.CenterCrop(image_size),
            T.ToTensor(),
            T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def save_checkpoint(model, path: Path, **info) -> None:
    """Save the weights plus what inference needs to use them (class names, image size)."""
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_name": MODEL_NAME,
            "classes": list(CLASSES),
            "image_size": IMAGE_SIZE,
            "state_dict": model.state_dict(),
            **info,
        },
        path,
    )


def load_checkpoint(path: Path, device: str = "cpu"):
    """Rebuild the model from a checkpoint. Returns ``(model, checkpoint_dict)``."""
    import torch

    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    model = build_model(num_classes=len(checkpoint["classes"]), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device).eval()
    return model, checkpoint


def pick_device() -> str:
    """Use a GPU when there is one (NVIDIA ``cuda`` or Apple ``mps``), else the CPU."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
