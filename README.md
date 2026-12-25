# SkinLesion-AI

AIS412, Team 04. We compare six deep learning models that classify skin lesion photos as benign or malignant.
This is a course benchmark, not a medical tool.

Read [reports/protocol.md](reports/protocol.md) first. It has the shared rules and a serious limitation of the dataset.

## Setup
```
pip install -r requirements.txt
```
Install the GPU version of PyTorch from pytorch.org if you have an NVIDIA GPU.

## Data
1. Put `SkinLesion_small_images.zip` (482 MB) in `data/processed/`. Do not unzip it yourself. Then run:
   ```
   python -m scripts.get_photos
   ```
   It puts the photos in the right place and checks them. If the zip is not there, it tries to download it from GitHub.
   You do not need the 9 GB dataset.
2. The final split is already here: `data/manifest.csv`. **Everyone must use this file. Do not change it or make it again.**

Load the data like this:
```python
from src.data.loaders import make_loader

train_loader = make_loader("train", batch_size=32)   # shuffled, with small random changes
val_loader = make_loader("val", batch_size=32)       # never changed

for batch in train_loader:
    images = batch["image"]    # [B, 3, 224, 224]
    labels = batch["label"]    # 0 = benign, 1 = malignant
```
If your pretrained model needs other numbers, use `make_loader("train", 32, mean=[...], std=[...], size=256)`.
On Windows, put your training code under `if __name__ == "__main__":`.

Use `val` while you work. Use `test` and `external` only once, at the very end.

<details><summary>How the shared data was made (only needed to check our work)</summary>

Put `Skin2025.zip` and `skin2025_metadata.csv` from https://data.mendeley.com/datasets/c8wkdtmpjj/3 into `data/raw/`.
`python -m scripts.run_all` runs every step. It refuses to run while `data/manifest.csv` exists.
</details>

## DermLIP
Accept the terms at https://huggingface.co/redlessone/DermLIP_ViT-B-16 and run `hf auth login` once. Then:
```
python -m scripts.run_dermlip --experiment e1
python -m scripts.run_dermlip --experiment e2
python -m scripts.check_shortcuts
```

## Tests
```
python -m pytest
```

## For the other models
- Start your own branch from `main`: `git switch -c feature/<your model>`.
- Return scores of shape `[B, 2]`: column 0 = benign, column 1 = malignant.
- Take the learning rates, epochs and other settings from `configs/base.yaml`.
- Save `predictions_val.csv` with `image_id,label,p_malignant,prediction` in `experiments/runs/<your run>/`.
