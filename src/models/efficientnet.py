"""EfficientNet-B0 classifier used by the SkinLesion-AI benchmark."""

from torch import nn
from torchvision.models import EfficientNet_B0_Weights, efficientnet_b0


def build_efficientnet(num_classes=2, weights=EfficientNet_B0_Weights.IMAGENET1K_V1):
    """Build an ImageNet-pretrained EfficientNet-B0 with a task-specific head.

    Output column 0 represents benign and output column 1 represents malignant.
    Pass ``weights=None`` to build the architecture without pretrained weights
    (useful for offline tests).
    """
    if num_classes != 2:
        raise ValueError("The SkinLesion-AI task requires exactly two classes.")

    model = efficientnet_b0(weights=weights)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def set_backbone_trainable(model, trainable):
    """Freeze or unfreeze the convolutional feature extractor (not the head)."""
    for parameter in model.features.parameters():
        parameter.requires_grad = trainable


def count_parameters(model, trainable_only=False):
    """Return the total or trainable parameter count."""
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if not trainable_only or parameter.requires_grad
    )
