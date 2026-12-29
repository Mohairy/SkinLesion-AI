# SkinLesion-AI

**Can a model that detects skin cancer still do it at a hospital it has never seen?**

This repository compares six deep learning models that classify dermoscopic photos of skin lesions as **benign** or **malignant**.
All six use the same photos, the same split and the same scoring, so the results can be compared directly.

![Macro F1 of every model on known hospitals and on unseen hospitals](reports/figures/test_vs_external.png)

**Main finding:** the supervised models reach a macro F1 of 0.90 to 0.98 on new patients from known hospitals.
On hospitals they have never seen, the same models fall to 0.44 to 0.69, mostly because they miss cancers.

> [!WARNING]
> This is research code, not a medical tool. Do not use it for diagnosis.

## Contents
- [Why the scores drop](#why-the-scores-drop)
- [How it works](#how-it-works)
- [Models](#models)
- [Results](#results)
- [Demo website](#demo-website)
- [Quick start](#quick-start)
- [Repository structure](#repository-structure)
- [Limitations](#limitations)

## Why the scores drop

In the [Skin2025](https://data.mendeley.com/datasets/c8wkdtmpjj/3) dataset, almost every hospital supplied photos of only one class.
A model can therefore learn the *style of the hospital* instead of the *disease*.

We tested this directly. A simple classifier that sees only the hospital and the original photo size, and never the lesion, scores above 0.99 macro F1 on validation photos.
A high score on this dataset is not proof that a model recognises cancer.

For this reason, every model here is tested twice:

| Split | Benign | Malignant | Total | Purpose |
|---|---:|---:|---:|---|
| `train` | 4,997 | 4,977 | 9,974 | Learning |
| `val` | 1,071 | 1,067 | 2,138 | Choosing the best epoch |
| `test` | 1,071 | 1,067 | 2,138 | New patients, same hospitals as in training |
| `external` | 1,955 | 2,828 | 4,783 | Hospitals never seen in training |

Hospital style is probably not the only cause. The external photos also seem harder: DermLIP zero-shot, which was never trained on this data, drops too.

## How it works

```mermaid
flowchart LR
    A[20,000 photos] --> B[Cut off the black<br/>lens frame and resize]
    B --> C[Link photos of the same<br/>patient or lesion]
    C --> D[Keep each group<br/>in one split]
    D --> E[Train six models<br/>with shared rules]
    E --> F[Known hospitals<br/>test]
    E --> G[Unseen hospitals<br/>external]
```

1. **Clean the photos.** The black lens frame came almost only from one hospital that sent only cancer photos, so it is cut off. Every photo becomes a 256 x 256 square.
2. **Prevent data leakage.** In the official split, 1,168 patients and 982 lesions appear in more than one part. Here, photos are grouped by patient ID, lesion ID, near-copies and matching skin details (SIFT), and each group stays in one split.
3. **Use the same rules for every model.** The optimizer, learning rates, early stopping, threshold and metrics are shared.
4. **Keep the final test final.** Settings are chosen on `val`. The run scripts refuse to score `test` or `external` twice for the same run.

The full rules are in [reports/protocol.md](reports/protocol.md).

## Models

Each model was run in two setups.

| Model | What it is | Setup 1 | Setup 2 | Details |
|---|---|---|---|---|
| **DermLIP** | Dermatology image and text model (ViT-B/16) | Zero-shot: compares the photo with sentences, no training | Linear probe on frozen features | [Report](reports/dermlip.md) |
| **PanDerm** | Dermatology image model (ViT-B/16) | Linear probe on frozen features | MLP probe on frozen features | [Report](reports/panderm.md) |
| **Swin-T** | Vision transformer with shifted windows | Frozen, new head | Last stage fine-tuned | [Notebook](src/models/swin_experiments.ipynb) |
| **EfficientNet-B0** | Efficient CNN | Frozen, new head | Fully fine-tuned | [Report](reports/efficientnet.md) |
| **MobileViT-S** | Small CNN and transformer hybrid | Frozen, new head | Fine-tuned | [Report](notebooks/mobilevit/README.md) |
| **LGGC-Net** | Small CNN with attention (0.8M parameters), trained from scratch | Full model | Without graph attention | [Report](reports/lggcnet.md) |

## Results

Seed 42, threshold 0.5. **Cancers found** is the share of malignant photos that the model detects (recall).

| Model | Setup | Macro F1, `test` | Macro F1, `external` | Cancers found, `test` | Cancers found, `external` |
|---|---|---:|---:|---:|---:|
| DermLIP | Zero-shot | 0.770 | 0.637 | 60.7% | 44.5% |
| DermLIP | Linear probe | 0.965 | 0.648 | 96.7% | 47.2% |
| PanDerm | Linear probe | 0.956 | 0.666 | 95.3% | 50.4% |
| PanDerm | MLP probe | 0.973 | 0.632 | 98.0% | 43.9% |
| Swin-T | Frozen | 0.916 | 0.650 | 91.5% | 51.3% |
| Swin-T | Fine-tuned | 0.965 | **0.693** | 96.9% | 57.0% |
| EfficientNet-B0 | Frozen | 0.917 | 0.666 | 94.0% | 58.7% |
| EfficientNet-B0 | Fine-tuned | **0.980** | 0.619 | 97.7% | 41.9% |
| MobileViT-S | Frozen | 0.899 | 0.614 | 93.3% | 48.5% |
| MobileViT-S | Fine-tuned | 0.972 | 0.606 | 98.2% | 41.1% |
| LGGC-Net | Full | 0.919 | 0.443 | 88.8% | 17.5% |
| LGGC-Net | No graph attention | 0.924 | 0.609 | 93.4% | 45.0% |

- **Best on known hospitals:** EfficientNet-B0, fine-tuned (0.980).
- **Best on unseen hospitals:** Swin-T, fine-tuned (0.693). It still misses 43% of the cancers there.
- **More training did not always help.** For EfficientNet-B0, MobileViT-S and PanDerm, the second setup is better on `test` but worse on `external`.

### Reducing the drop

An extra MobileViT-S experiment used stronger augmentation and gave less weight to photos that are easy to guess from shortcuts.
This raised external macro F1 from 0.606 to 0.693. Adapting its batch normalisation to the new hospitals' photos, without using their labels, raised it to **0.794**.

This result is not ranked with the others, because the adaptation step uses the external photos themselves.
See the [MobileViT report](notebooks/mobilevit/README.md).

## Demo website

![The demo website after checking a photo](reports/figures/demo.png)

Add a photo and see the DermLIP answer, the parts of the photo that mattered most, and the scores of all six models.
The photo is checked on your own computer. It is not saved or sent anywhere.

1. Accept the terms on the [DermLIP page](https://huggingface.co/redlessone/DermLIP_ViT-B-16) and run `hf auth login` (first time only).
2. After [installing](#1-install), run:
```bash
python -m demo.app
```
On Windows you can also double-click `start_demo.bat`. The page opens at http://127.0.0.1:5000. No dataset or GPU is needed, but the example photos appear only if you have the dataset.

The screenshot shows a real melanoma that the model gets wrong. The model learned only from dermoscopic photos, so be careful with other photos. The demo warns you when a photo looks unusual.

## Quick start

### 1. Install
```bash
git clone https://github.com/Mohairy/SkinLesion-AI.git
cd SkinLesion-AI
pip install -r requirements.txt
```
For an NVIDIA GPU, install the matching PyTorch version from [pytorch.org](https://pytorch.org/get-started/locally/).

### 2. Check the results without the dataset
The predictions of most models are saved in this repository, so you can calculate their scores again without a GPU or any photos:
```bash
python -m scripts.evaluate --run-dir experiments/runs/dermlip_e2_seed42 --split external
python -m pytest
```

### 3. Get the photos
Download `Skin2025.zip` (about 9 GB) and `skin2025_metadata.csv` from [Mendeley Data](https://data.mendeley.com/datasets/c8wkdtmpjj/3), put both in `data/raw/`, and run:
```bash
python -m scripts.prepare_images
```
Do not unzip the file. The final split is already in [data/manifest.csv](data/manifest.csv).

### 4. Run a model
The seed 42 results are locked, so choose a new seed:
```bash
python -m scripts.run_dermlip --experiment e2 --seed 7
python -m scripts.run_efficientnet --experiment e2 --seed 7
python -m scripts.run_lggcnet --experiment e2 --seed 7      # needs an NVIDIA GPU
```
`e1` and `e2` are the two setups in the [Models](#models) table. These commands train the model and score it on `val`.
After that, add `--split test` or `--split external` for the final scores.

For DermLIP, first accept the terms on its [Hugging Face page](https://huggingface.co/redlessone/DermLIP_ViT-B-16) and run `hf auth login`.
Swin-T, MobileViT-S and PanDerm run from their notebooks.

### Use the data in your own model
```python
from src.data.loaders import make_loader

if __name__ == "__main__":
    train_loader = make_loader("train", batch_size=32)
    for batch in train_loader:
        images = batch["image"]    # [B, 3, 224, 224]
        labels = batch["label"]    # 0 = benign, 1 = malignant
```

## Repository structure
```
configs/        Settings for each model, and the DermLIP sentences
demo/           The demo website
data/           The final split and the linked photo pairs
experiments/    Saved predictions, scores and confusion matrices
notebooks/      Training notebooks
reports/        Shared protocol and a report for most models
scripts/        Commands for data preparation, training and checks
src/            Data loading, models, training and evaluation code
tests/          Automatic tests
```

## Limitations
- Each external hospital also supplied only one class, so `external` is a fairer test but not a perfect one.
- 9,480 of the photos have no patient ID. We can say "no known leakage", but not "no leakage".
- DermLIP and PanDerm were pretrained on large skin photo collections that may include some of the test photos.
- Some photos that are now in `test` or `external` were used in early development checks, before the split was final. The [protocol](reports/protocol.md) explains this.
- The main results use one seed. Small differences between models may be chance.

## Data and model terms
- **Photos:** Skin2025 v3, [doi:10.17632/c8wkdtmpjj.3](https://doi.org/10.17632/c8wkdtmpjj.3). The photos are not stored in this repository.
- **DermLIP weights:** non-commercial research only. From Yan et al., *Derm1M*, ICCV 2025.
- **PanDerm weights:** CC BY-NC-ND 4.0.
- **LGGC-Net:** Sarker, Kabir and Hossain, *Scientific Reports*, 2026, [doi:10.1038/s41598-026-48724-8](https://doi.org/10.1038/s41598-026-48724-8).

Check the terms of the dataset and of each model before you reuse them.
