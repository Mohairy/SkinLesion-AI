"""Turn all images into DermLIP features once, then save them to disk.

DermLIP is frozen, so an image always gives the same features.
Saving them means we do the slow part only one time, even if the split changes.
"""
import hashlib
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data.dataset import SkinLesionDataset
from src.models.dermlip import encode_images


def get_all_features(clip_model, transform, image_ids, image_paths, config, device):
    """Return one row of features for each image, in the same order as image_ids."""
    # The file name depends on the model, the preprocessing and the images themselves.
    # If any of them changes, a new file is made, so old features are never mixed in.
    description = config["model"]["repo_id"] + config["model"]["revision"] + str(transform)
    for image_id, image_path in zip(image_ids, image_paths):
        size = os.path.getsize(os.path.join(config["data"]["root"], image_path))
        description += image_id + str(size)  # if the photos are made again, the sizes change
    code = hashlib.sha256(description.encode()).hexdigest()[:12]
    folder = config["model"]["cache_dir"]
    path = os.path.join(folder, "features_" + code + ".npy")

    if not os.path.exists(path):
        # Labels are not needed to make features, so we put 0 everywhere.
        table = pd.DataFrame({"image_id": image_ids, "relative_path": image_paths, "label": 0, "split": "all"})
        dataset = SkinLesionDataset(table, "all", config["data"]["root"], transform)
        loader = DataLoader(
            dataset,
            batch_size=config["model"]["encode_batch_size"],
            shuffle=False,
            num_workers=config["data"]["num_workers"],
        )
        all_features = []
        for number, batch in enumerate(loader):
            features = encode_images(clip_model, batch["image"].to(device))
            all_features.append(features.cpu().numpy())
            if number % 25 == 0:
                print(f"features: batch {number + 1} of {len(loader)}", flush=True)

        os.makedirs(folder, exist_ok=True)
        # Save under a temporary name first, so a crash never leaves half a file.
        temporary_path = path + ".tmp.npy"
        np.save(temporary_path, np.concatenate(all_features))
        os.replace(temporary_path, path)

    features = np.load(path)
    if len(features) != len(image_ids):
        raise ValueError("saved features are wrong, delete " + path)
    return torch.from_numpy(features)


def get_features(clip_model, transform, manifest, split, config, device):
    """Return features, labels and image ids for one split."""
    table = manifest.sort_values("image_id").reset_index(drop=True)
    all_features = get_all_features(
        clip_model, transform, table["image_id"].tolist(), table["relative_path"].tolist(), config, device
    )
    rows = table[table["split"] == split]
    features = all_features[rows.index.to_numpy()]
    labels = torch.tensor(rows["label"].to_numpy()).long()
    return features.to(device), labels.to(device), rows["image_id"].tolist()
