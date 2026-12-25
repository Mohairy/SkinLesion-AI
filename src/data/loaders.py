"""The easy way for every model to get its data.

from src.data.loaders import make_loader
train_loader = make_loader("train", batch_size=32)
val_loader = make_loader("val", batch_size=32)

for batch in train_loader:
    batch["image"]      # tensor [B, 3, 224, 224]
    batch["label"]      # tensor [B], 0 = benign, 1 = malignant
    batch["image_id"]   # list of names, needed for the prediction file
"""
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SkinLesionDataset, load_manifest
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD, get_eval_transform, get_train_transform
from src.utils.config import read_yaml


def make_loader(split, batch_size, mean=IMAGENET_MEAN, std=IMAGENET_STD, size=224, config=None):
    """Only the training photos are shuffled and randomly changed."""
    if config is None:
        config = read_yaml("configs/base.yaml")

    is_train = split == "train"
    if is_train:
        transform = get_train_transform(mean, std, size)
    else:
        transform = get_eval_transform(mean, std, size)

    manifest = load_manifest(config["data"]["manifest"])
    dataset = SkinLesionDataset(manifest, split, config["data"]["root"], transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=is_train,
        num_workers=config["data"]["num_workers"],
        generator=torch.Generator().manual_seed(config["seed"]),  # same order every run
    )
