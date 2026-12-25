"""Read the image list (manifest) and load images. Shared by all six models."""
import os

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset

COLUMNS = ["image_id", "relative_path", "label", "group_id", "split"]


def load_manifest(path):
    """Read manifest.csv and stop if anything in it is wrong."""
    table = pd.read_csv(path)

    for column in COLUMNS:
        if column not in table.columns:
            raise ValueError("manifest is missing the column: " + column)
        if table[column].isna().any():
            raise ValueError("manifest has empty cells in: " + column)

    if table["image_id"].duplicated().any():
        raise ValueError("the same image_id appears twice")
    if not table["label"].isin([0, 1]).all():
        raise ValueError("label must be 0 (benign) or 1 (malignant)")
    if not table["split"].isin(["train", "val", "test", "external"]).all():
        raise ValueError("split must be train, val, test or external")

    # All photos of one patient/lesion have the same group_id.
    # A group must stay inside ONE split, otherwise the test is not fair.
    splits_per_group = table.groupby("group_id")["split"].nunique()
    if splits_per_group.max() > 1:
        raise ValueError("data leakage: a group is in more than one split")

    return table


class SkinLesionDataset(Dataset):
    """Gives one image at a time, with its label and its id."""

    def __init__(self, manifest, split, image_folder, transform):
        self.table = manifest[manifest["split"] == split].reset_index(drop=True)
        self.image_folder = image_folder
        self.transform = transform

    def __len__(self):
        return len(self.table)

    def __getitem__(self, index):
        row = self.table.iloc[index]
        path = os.path.join(self.image_folder, row["relative_path"])
        image = Image.open(path).convert("RGB")
        image = self.transform(image)
        return {"image": image, "label": int(row["label"]), "image_id": row["image_id"]}
