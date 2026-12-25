"""STEP 3 of the shared data work: divide the images into train, val, test and external.

python -m scripts.make_splits

Rule: photos of the same patient, the same lesion, or almost identical photos
make one GROUP. A whole group goes to one split, so the test stays fair.

  train     the models learn from these
  val       we choose settings with these
  test      final exam: new patients, but the same hospitals as in train
  external  harder final exam: hospitals that the models have NEVER seen

Why external? Almost every hospital sent only benign or only malignant photos, so a model
can learn the hospital style instead of the disease. That trick does not work on new hospitals.
"""
import os

import networkx as nx
import numpy as np
import pandas as pd

from src.data.dataset import load_manifest

METADATA_PATH = "data/raw/skin2025_metadata.csv"
AUDIT_PATH = "data/processed/audit.csv"
SAME_LESION_PATH = "data/same_lesion_pairs.csv"  # made by find_same_lesions.py
MANIFEST_PATH = "data/manifest.csv"
SPLIT_SIZES = {"train": 0.70, "val": 0.15, "test": 0.15}
SEED = 42

# These hospitals are kept out of train, val and test (the start of the "attribution" text).
EXTERNAL_HOSPITALS = (
    "Anonymous",                                         # malignant
    "Memorial Sloan Kettering",                          # benign, like all below
    "Department of Dermatology, University of Athens",
    "Hospital Italiano de Buenos Aires",
    "Sydney Melanoma Diagnostic Center",
    "The University of Queensland Diamantina",
    '"Repeated dermoscopic images',
)
MAX_DIFFERENCE = 15  # look codes have 256 bits. We looked at real pairs: up to 15 they are the same photo


def find_similar_pairs(look_codes, max_difference):
    """Compare every image with every other image. Returns pairs of positions."""
    bits = []
    for code in look_codes:
        bits.append(np.unpackbits(np.frombuffer(bytes.fromhex(code), dtype=np.uint8)))
    bits = np.array(bits, dtype=np.float32)
    ones = bits.sum(axis=1)

    pairs = []
    step = 1000
    for start in range(0, len(bits), step):
        block = bits[start:start + step]
        # number of different bits = ones in A + ones in B - 2 * ones in both
        both = block @ bits.T
        different = ones[start:start + step, None] + ones[None, :] - 2 * both
        rows, columns = np.where(different <= max_difference)
        for row, column in zip(rows, columns):
            if start + row < column:
                pairs.append((start + row, column))
    return pairs


def make_groups(table, similar_pairs, same_lesion_pairs):
    """Connect related images. Everything connected becomes one group."""
    graph = nx.Graph()
    names = table["image_name"].tolist()
    graph.add_nodes_from(names)

    for column in ["patient_id", "lesion_id"]:
        known = table[table[column].notna()]
        for value, images in known.groupby(column):
            images = images["image_name"].tolist()
            for other in images[1:]:
                graph.add_edge(images[0], other)

    for first, second in similar_pairs:
        graph.add_edge(names[first], names[second])
    for first, second in zip(same_lesion_pairs["first"], same_lesion_pairs["second"]):
        graph.add_edge(first, second)

    group_of = {}
    for images in nx.connected_components(graph):
        group_name = "group_" + min(images)
        for image in images:
            group_of[image] = group_name
    return table["image_name"].map(group_of)


def remove_mixed_external(table):
    """If a group has photos from an external AND a training hospital, drop its external photos."""
    has_internal = table.groupby("group_id")["is_external"].transform("min") == False
    mixed = table["is_external"] & has_internal
    print("external photos removed because they are linked to a training hospital:", mixed.sum())
    return table[~mixed].reset_index(drop=True)


def choose_splits(table, seed):
    """Give each group to the split that still needs that kind of image the most."""
    needed = {}
    for split, size in SPLIT_SIZES.items():
        for label in [0, 1]:
            needed[(split, label)] = size * (table["label"] == label).sum()
    remaining = dict(needed)

    # Mix the groups, then place the biggest first (they are the hardest to fit).
    groups = table.groupby("group_id")["label"].agg(["size", "sum"])
    groups = groups.sample(frac=1, random_state=seed)
    groups = groups.sort_values("size", ascending=False, kind="stable")

    split_of = {}
    for group_id, row in groups.iterrows():
        malignant = row["sum"]
        benign = row["size"] - row["sum"]
        main_label = 1 if malignant >= benign else 0

        best_split = None
        best_need = None
        for split in SPLIT_SIZES:
            need = remaining[(split, main_label)] / needed[(split, main_label)]
            if best_need is None or need > best_need:
                best_split = split
                best_need = need

        split_of[group_id] = best_split
        remaining[(best_split, 0)] -= benign
        remaining[(best_split, 1)] -= malignant
    return table["group_id"].map(split_of)


def make_splits(metadata_path, audit_path, same_lesion_path, manifest_path):
    if os.path.exists(manifest_path):
        raise SystemExit(f"The splits are locked: {manifest_path} already exists.")

    metadata = pd.read_csv(metadata_path, low_memory=False)
    audit = pd.read_csv(audit_path)
    table = metadata.merge(audit, on="image_name")
    table = table[~table["is_broken"]]

    # Keep only dermoscope photos. Of the 954 others, 899 are benign, so the photo type
    # would give away the answer. They are also a different kind of medical photo.
    is_dermoscopic = table["image_type"] == "dermoscopic"
    print("photos removed because they are not dermoscopic:", (~is_dermoscopic).sum())
    table = table[is_dermoscopic]

    table = table.sort_values("image_name").reset_index(drop=True)
    table["label"] = table["class"].map({"Benign": 0, "Malignant": 1})

    pairs = find_similar_pairs(table["look_code"], MAX_DIFFERENCE)
    print("almost identical pairs:", len(pairs))
    table["group_id"] = make_groups(table, pairs, pd.read_csv(same_lesion_path))

    table["is_external"] = table["attribution"].str.startswith(EXTERNAL_HOSPITALS)
    table = remove_mixed_external(table)
    internal = table[~table["is_external"]]
    table["split"] = choose_splits(internal, SEED)  # external rows stay empty here
    table["split"] = table["split"].fillna("external")

    manifest = pd.DataFrame({
        "image_id": table["isic_id"],
        "relative_path": table["image_name"],
        "label": table["label"],
        "group_id": table["group_id"],
        "split": table["split"],
    })
    manifest.to_csv(manifest_path, index=False)
    load_manifest(manifest_path)  # checks for leakage and other mistakes

    print("groups:", manifest["group_id"].nunique())
    print(pd.crosstab(manifest["split"], manifest["label"]))
    return manifest


if __name__ == "__main__":
    make_splits(METADATA_PATH, AUDIT_PATH, SAME_LESION_PATH, MANIFEST_PATH)
