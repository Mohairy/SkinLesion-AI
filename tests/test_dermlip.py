"""Quick checks with fake images and a fake model. No download needed."""
import pandas as pd
import pytest
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

import scripts.run_dermlip as script
from src.data.dataset import load_manifest
from src.models.dermlip import DermLIPClassifier, LinearProbe, ZeroShotHead, encode_classes, load_prompts
from src.utils.config import check_config, load_config


class FakeClip(nn.Module):
    """Pretends that dark photos match benign text and bright photos match malignant text."""

    def __init__(self):
        super().__init__()
        self.logit_scale = torch.tensor(100.0).log()

    def encode_image(self, images):
        brightness = images.mean(dim=(1, 2, 3))
        return torch.stack([1 - brightness, brightness], dim=1)

    def encode_text(self, tokens):
        return torch.stack([1 - tokens, tokens], dim=1)


def fake_tokenizer(sentences):
    numbers = []
    for sentence in sentences:
        is_benign = "benign" in sentence or "non-cancerous" in sentence
        numbers.append(0.0 if is_benign else 1.0)
    return torch.tensor(numbers)


def fake_load(repo_id, revision, device):
    return FakeClip().to(device), transforms.ToTensor(), fake_tokenizer


@pytest.fixture
def config(tmp_path, monkeypatch):
    rows = []
    for i in range(90):
        label = i % 2
        color = (190 if label == 1 else 60) + i % 20
        Image.new("RGB", (16, 16), (color, color, color)).save(tmp_path / f"{i}.png")
        split = "train"
        if i >= 60:
            split = "val"
        if i >= 76:
            split = "test"
        rows.append({"image_id": f"img{i}", "relative_path": f"{i}.png", "label": label,
                     "group_id": f"g{i}", "split": split})
    pd.DataFrame(rows).to_csv(tmp_path / "manifest.csv", index=False)

    settings = load_config("configs/dermlip.yaml")
    settings["data"]["root"] = str(tmp_path)
    settings["data"]["manifest"] = str(tmp_path / "manifest.csv")
    settings["data"]["num_workers"] = 0
    # Only 60 fake training images = 2 steps per epoch, so learn faster here.
    settings["training"]["head_lr"] = 0.1
    settings["model"]["cache_dir"] = str(tmp_path / "cache")
    settings["output_dir"] = str(tmp_path / "runs")
    monkeypatch.setattr(script, "load_dermlip", fake_load)
    return settings


def test_prompts_are_balanced():
    prompts = load_prompts("configs/prompts.json")
    assert len(prompts["benign"]) == 12
    assert len(prompts["malignant"]) == 12


def test_class_order_is_benign_then_malignant():
    vectors = encode_classes(FakeClip(), fake_tokenizer, load_prompts("configs/prompts.json"), "cpu")
    assert vectors.tolist() == [[1, 0], [0, 1]]


def test_model_gives_two_scores_per_image():
    images = torch.rand(4, 3, 8, 8)
    assert DermLIPClassifier(FakeClip(), ZeroShotHead(torch.eye(2), 100))(images).shape == (4, 2)
    assert DermLIPClassifier(FakeClip(), LinearProbe(2))(images).shape == (4, 2)


@pytest.mark.parametrize("experiment", ["e1", "e2"])
def test_full_run(config, experiment):
    first = script.run(experiment, "val", config)
    assert first["number_of_images"] == 16
    assert first["roc_auc"] == 1.0
    assert script.run(experiment, "val", config) == first  # repeatable

    test_result = script.run(experiment, "test", config)
    assert test_result["number_of_images"] == 14
    with pytest.raises(SystemExit, match="already used"):
        script.run(experiment, "test", config)


def test_test_set_is_protected(config):
    with pytest.raises(SystemExit, match="validation first"):
        script.run("e1", "test", config)
    script.run("e1", "val", config)
    config["evaluation"]["threshold"] = 0.4
    with pytest.raises(SystemExit, match="changed"):
        script.run("e1", "test", config)


def test_leakage_is_rejected(config):
    path = config["data"]["manifest"]
    table = pd.read_csv(path)
    table.loc[89, "group_id"] = "g0"
    table.to_csv(path, index=False)
    with pytest.raises(ValueError, match="leakage"):
        load_manifest(path)


def test_wrong_settings_are_rejected(config):
    config["training"]["selection_metric"] = "accuracy"
    with pytest.raises(ValueError):
        check_config(config)
