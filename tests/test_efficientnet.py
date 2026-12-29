"""Architecture tests that do not download ImageNet weights."""

import torch
from torch import nn
from torchvision.models import EfficientNet_B0_Weights

from src.models.efficientnet import build_efficientnet, count_parameters, set_backbone_trainable


def test_efficientnet_has_two_class_outputs_without_pretrained_download():
    model = build_efficientnet(weights=None)
    assert model.classifier[1].in_features == 1280
    assert model.classifier[1].out_features == 2
    model.eval()
    with torch.no_grad():
        output = model(torch.randn(2, 3, 224, 224))
    assert output.shape == (2, 2)


def test_freezing_backbone_leaves_only_classifier_trainable():
    model = build_efficientnet(weights=None)
    set_backbone_trainable(model, False)
    assert all(not parameter.requires_grad for parameter in model.features.parameters())
    assert all(parameter.requires_grad for parameter in model.classifier.parameters())
    assert count_parameters(model, trainable_only=True) == 1280 * 2 + 2


def test_unfreezing_backbone_makes_all_parameters_trainable():
    model = build_efficientnet(weights=None)
    set_backbone_trainable(model, True)
    assert all(parameter.requires_grad for parameter in model.parameters())
    assert count_parameters(model, trainable_only=True) == count_parameters(model)
