"""Quick checks of the shared data work, with a small fake dataset."""
import zipfile

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from scripts.make_splits import find_similar_pairs, make_splits
from scripts.prepare_images import find_square, make_look_code, prepare
from src.data.dataset import SkinLesionDataset, load_manifest
from src.data.loaders import make_loader
from src.data.transforms import get_eval_transform, get_train_transform


def make_fake_dataset(folder):
    random = np.random.default_rng(0)
    rows = []
    with zipfile.ZipFile(folder / "data.zip", "w") as archive:
        for i in range(200):
            label = "Malignant" if i % 2 else "Benign"
            name = f"ISIC_{i:04d}.jpg"
            blocks = random.integers(0, 255, (12, 15, 3), dtype=np.uint8)
            image = Image.fromarray(blocks).resize((450, 360), Image.Resampling.BICUBIC)
            if i == 199:  # image 199 is a smaller copy of image 197
                image = previous.resize((300, 240))
            if i == 197:
                previous = image
            image.save(folder / name, quality=95)
            archive.write(folder / name, f"Train/{label}/{name}")
            rows.append({
                "image_name": name, "isic_id": name[:-4], "class": label,
                "image_type": "clinical: overview" if i in (180, 181) else "dermoscopic",
                "attribution": "Anonymous" if 140 <= i < 160 else "Hospital A",
                "patient_id": f"P{i // 6}_{i % 2}" if i < 90 else None,
                "lesion_id": f"L{i // 4}_{i % 2}" if 80 < i < 140 else None,
            })
    pd.DataFrame(rows).to_csv(folder / "meta.csv", index=False)


def test_prepare_and_split(tmp_path):
    make_fake_dataset(tmp_path)
    meta, audit, manifest_path = tmp_path / "meta.csv", tmp_path / "audit.csv", tmp_path / "manifest.csv"
    prepare(tmp_path / "data.zip", meta, tmp_path / "small", audit, workers=2)
    # pretend that an external photo (140) and a normal photo (130) show the same skin spot
    pairs = tmp_path / "pairs.csv"
    pairs.write_text("first,second,matching_details\nISIC_0140.jpg,ISIC_0130.jpg,20\n")
    make_splits(meta, audit, pairs, manifest_path)

    table = load_manifest(manifest_path).merge(pd.read_csv(meta), left_on="image_id", right_on="isic_id")
    # 200 photos - 2 not dermoscopic - 1 external photo linked to a training hospital
    assert len(table) == 197
    assert "ISIC_0140" not in table["image_id"].tolist()
    # hospitals are either external or not, never both
    assert (table[table["split"] == "external"]["attribution"] == "Anonymous").all()
    assert (table[table["split"] != "external"]["attribution"] != "Anonymous").all()
    table = table[table["split"] != "external"]
    # no patient and no lesion is in two splits
    assert table.groupby("patient_id")["split"].nunique().max() == 1
    assert table.groupby("lesion_id")["split"].nunique().max() == 1
    # the resized copy is in the same group as the original
    groups = table.set_index("image_id")["group_id"]
    assert groups["ISIC_0197"] == groups["ISIC_0199"]
    # sizes are close to 70 / 15 / 15 for both labels
    for label in [0, 1]:
        counts = table[table["label"] == label]["split"].value_counts()
        total = counts.sum()
        assert abs(counts["train"] - 0.70 * total) <= 3
        assert abs(counts["val"] - 0.15 * total) <= 3
        assert abs(counts["test"] - 0.15 * total) <= 3

    # images load in the correct shape
    data = SkinLesionDataset(load_manifest(manifest_path), "train", tmp_path / "small", get_train_transform())
    assert data[0]["image"].shape == (3, 224, 224)
    data.transform = get_eval_transform()
    assert torch.equal(data[0]["image"], data[0]["image"])

    # the shared loaders: training is shuffled, the others keep the manifest order
    config = {"seed": 42, "data": {"root": str(tmp_path / "small"), "manifest": str(manifest_path), "num_workers": 0}}
    train_batch = next(iter(make_loader("train", 8, config=config)))
    again = next(iter(make_loader("train", 8, config=config)))
    assert train_batch["image"].shape == (8, 3, 224, 224)
    assert train_batch["image_id"] == again["image_id"]
    order = load_manifest(manifest_path)
    for split in ["val", "test", "external"]:
        batch = next(iter(make_loader(split, 8, config=config)))
        expected = order[order["split"] == split]
        assert batch["image_id"] == expected["image_id"].tolist()[:8]
        assert batch["label"].tolist() == expected["label"].tolist()[:8]

    # a second run must not change the locked splits
    with pytest.raises(SystemExit, match="locked"):
        make_splits(meta, audit, pairs, manifest_path)


def test_black_lens_frame_is_removed():
    y, x = np.mgrid[0:300, 0:400]
    # big, small and off-centre round pictures: (radius, middle x, middle y)
    for radius, middle_x, middle_y in [(170, 200, 150), (130, 200, 150), (70, 200, 150), (80, 120, 100)]:
        inside = (x - middle_x) ** 2 + (y - middle_y) ** 2 < radius ** 2
        photo = Image.fromarray(np.where(inside, 180, 5).astype(np.uint8)).convert("RGB")
        box, part = find_square(photo)
        assert part < 1
        assert np.array(photo.crop(box)).min() > 100  # no black left
    plain = Image.new("RGB", (400, 300), (180, 150, 140))
    assert find_square(plain) == ((50, 0, 350, 300), 1.0)


def test_similar_pairs():
    random = np.random.default_rng(1)
    first = Image.fromarray(random.integers(0, 255, (16, 17), dtype=np.uint8))
    second = Image.fromarray(random.integers(0, 255, (16, 17), dtype=np.uint8))
    codes = [make_look_code(first), make_look_code(second), make_look_code(first)]
    assert find_similar_pairs(codes, 10) == [(0, 2)]
