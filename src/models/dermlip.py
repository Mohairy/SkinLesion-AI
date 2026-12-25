"""DermLIP model.

DermLIP has two parts:
  - an image encoder: turns a photo into a list of numbers (a "feature")
  - a text encoder:   turns a sentence into a list of numbers of the same size
A photo and a sentence that match get similar numbers.

E1 (zero-shot):    compare the photo with sentences. No training.
E2 (linear probe): ignore the text and train one small layer on the photo features.

Both give 2 scores per image: column 0 = benign, column 1 = malignant.
"""
import json

import open_clip
import torch
import torch.nn as nn
from huggingface_hub import snapshot_download

CLASS_NAMES = ["benign", "malignant"]  # position 0 and position 1 = the label numbers


def load_dermlip(repo_id, revision, device):
    """Download the pretrained model (first time only) and load it."""
    folder = snapshot_download(
        repo_id,
        revision=revision,
        allow_patterns=["*.json", "*.txt", "open_clip_model.safetensors"],
        max_workers=1,  # one file at a time: avoids a Windows permission error
    )
    clip_model, _, transform = open_clip.create_model_and_transforms("local-dir:" + folder)
    tokenizer = open_clip.get_tokenizer("local-dir:" + folder)

    # Freeze: DermLIP itself is never changed in our experiments.
    for parameter in clip_model.parameters():
        parameter.requires_grad = False

    clip_model = clip_model.to(device)
    clip_model.eval()
    return clip_model, transform, tokenizer


def load_prompts(path):
    """Build all sentences for each class: every template with every phrase."""
    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    prompts = {}
    for class_name in CLASS_NAMES:
        sentences = []
        for template in data["templates"]:
            for phrase in data["classes"][class_name]:
                sentences.append(template.format(phrase))
        prompts[class_name] = sentences
    return prompts


def make_length_one(vectors):
    """Scale each vector to length 1, so only its direction matters."""
    return vectors / vectors.norm(dim=-1, keepdim=True)


def encode_images(clip_model, images):
    with torch.no_grad():
        features = clip_model.encode_image(images)
    return make_length_one(features.float())


def encode_classes(clip_model, tokenizer, prompts, device):
    """Make ONE vector for each class by averaging its sentences."""
    class_vectors = []
    for class_name in CLASS_NAMES:
        tokens = tokenizer(prompts[class_name]).to(device)
        with torch.no_grad():
            sentence_vectors = clip_model.encode_text(tokens)
        sentence_vectors = make_length_one(sentence_vectors.float())
        average = sentence_vectors.mean(dim=0)
        class_vectors.append(make_length_one(average))
    return torch.stack(class_vectors)


class ZeroShotHead(nn.Module):
    """E1: how similar is the photo to each class?"""

    def __init__(self, class_vectors, scale):
        super().__init__()
        self.register_buffer("class_vectors", class_vectors)
        self.scale = scale  # a number stored inside the DermLIP checkpoint

    def forward(self, features):
        similarity = features @ self.class_vectors.T
        return self.scale * similarity


class LinearProbe(nn.Module):
    """E2: one trainable layer. It never sees any text."""

    def __init__(self, feature_size):
        super().__init__()
        self.register_buffer("mean", torch.zeros(feature_size))
        self.register_buffer("std", torch.ones(feature_size))
        self.linear = nn.Linear(feature_size, 2)

    def set_scaling(self, train_features):
        """Use TRAINING images only, so nothing leaks from val or test."""
        self.mean = train_features.mean(dim=0)
        self.std = train_features.std(dim=0) + 1e-6

    def forward(self, features):
        features = (features - self.mean) / self.std
        return self.linear(features)


class DermLIPClassifier(nn.Module):
    """The full model: images [B, 3, H, W] in, scores [B, 2] out."""

    def __init__(self, clip_model, head):
        super().__init__()
        self.clip_model = clip_model
        self.head = head

    def forward(self, images):
        features = encode_images(self.clip_model, images)
        return self.head(features)
