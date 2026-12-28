# Team 04 shared protocol

Every model follows these rules, so that the final comparison is fair.

## Task
Classify a skin lesion photo as **0 = benign** or **1 = malignant**.

## Data
- Dataset: Skin2025 v3 (DOI 10.17632/c8wkdtmpjj.3), 20,000 images, 10,000 per class.
- SHA-256 of `Skin2025.zip`: `f2bb02feb9746f5fa6f3d5fa376203da82b28515f145935b60227cece94d5f69`
- SHA-256 of `skin2025_metadata.csv`: `93582a15ba4a33055bc8f8207c8085ba77e02f43df93e49c3b42fdaa42284af1`
- Audit: no broken images, no label mismatch, 23 exact copies.
- The authors already applied hair removal, CLAHE, a bilateral filter and white balance. Do not repeat these.

### Our split
| Split | Benign | Malignant | Total | Use |
|---|---|---|---|---|
| train | 4,997 | 4,977 | 9,974 | Learning |
| val | 1,071 | 1,067 | 2,138 | Choosing settings and the best epoch |
| test | 1,071 | 1,067 | 2,138 | Final test: new patients, same hospitals |
| external | 1,955 | 2,828 | 4,783 | Final test: hospitals never seen in training |

**Do not use the official split.** 1,168 patients and 982 lesions appear in more than one of its parts (data leakage).

- Images stay in one split if they share a patient ID, a lesion ID, or are copies or near copies.
- Images are also linked if small skin details match (8 or more) or if they look extremely alike (DermLIP
  similarity of 0.975 or more). Linking too many images is safe; linking too few is leakage.
- 954 images that are not dermoscopic were removed. 899 of them are benign, so the image type gives away the label.
- 13 external images linked to a training hospital were removed.
- `python -m scripts.check_leakage` finds 0 shared patients, lesions, copies or linked images.
- **Remaining risk:** 9,480 of the images used have no patient ID and 1,265 have neither ID. Write "no known leakage",
  not "no leakage".

### Image preparation (`scripts/prepare_images.py`)
- The black round lens frame is cut off (4,037 images). It comes almost only from one hospital that sent only cancer images.
- Every image becomes a 256x256 square, so size and shape cannot reveal the hospital.
- In a check with frozen DermLIP features and an unseen hospital, an early version of this step raised macro F1 from
  0.819 to 0.920 (Barcelona + London to Vienna) and from 0.657 to 0.766 (Vienna to Barcelona + London).
- Training images get random flips and rotations up to 15 degrees. Validation and test images are never changed randomly.

## Serious limitation: the hospital can reveal the label
Almost every hospital in Skin2025 supplied only one class. For example, all 5,348 Barcelona images are malignant and all
4,147 Imperial College London images are benign. A simple model that sees **only** the hospital and the original photo
size, never the lesion, reaches macro F1 above 0.99 on validation (`python -m scripts.check_shortcuts`).

- A high `val` or `test` score does **not** prove that a model recognises cancer.
- **Always report `test` and `external` side by side.** A large drop on `external` suggests that the
  model relied on hospital style, but it is not proof: the external images are also harder. DermLIP zero-shot, which never
  trained on our data, drops too (ROC-AUC 0.890 to 0.832).
- `external` is fairer but not perfect: its hospitals also supplied one class each, and all its cancer images are labelled
  "Anonymous", so their hospital is unknown.
- Never give a model the hospital name or the original photo size.

## Manifest
`data/manifest.csv` has the columns `image_id, relative_path, label, group_id, split`.
Splits are `train`, `val`, `test` and `external`. This file is final. Nobody changes it or makes it again.

## Training defaults (`configs/base.yaml`)
| Setting | Value |
|---|---|
| Seed | 42 (then 123 and 2026 if time allows) |
| Loss | Cross-entropy on 2 raw scores |
| Optimizer | AdamW, weight decay 0.01 |
| Learning rate | 1e-3 for the head, 1e-4 for a pretrained backbone |
| Batch size | 32 (16 if GPU memory is short) |
| Epochs | At most 15; stop after 3 epochs without improvement |
| Best epoch | Highest validation macro F1 |
| Threshold | 0.5 |

## Model contract
- Input: images `[B, 3, H, W]`. Output: scores `[B, 2]`, column 0 = benign, column 1 = malignant.
- Prediction file columns: `image_id, label, p_malignant, prediction`.
- A model config file may contain only a `model` section, so nobody overrides shared settings by accident.

## Test set rule
Choose settings with `val` only. Use `test` and `external` once each, after all settings are locked.

**Disclosure:** before the final split existed, some images that are now in `test` were scored while we compared two ways of
preparing the images (Vienna, Barcelona and London only), and on early versions of the split. No final model was scored on
`test` at that time. Photos from the `external` hospitals were also part of those early split versions, but
never scored separately, and no setting was chosen from them.

## DermLIP experiments
- Checkpoint: `redlessone/DermLIP_ViT-B-16`, revision `2509ca14a9971bdee4a1e35d8c107754fd158631`.
  Non-commercial research only; do not redistribute the weights.
- **E1, zero-shot:** compare each image with fixed benign and malignant sentences
  (`configs/prompts.json`, 12 per class, written before any image was scored). No training.
- **E2, linear probe:** the image encoder stays frozen and one linear layer is trained on its features.
  Text is not used, because the layer learns the two classes directly from the training labels.
- Report E1 separately from the supervised models.
- Decided before the final evaluation: nothing is tuned after validation. Seed 42 is the main result. E2 is repeated with
  seeds 123 and 2026 to show how stable it is. E1 has no training, so it needs no repeats.
- DermLIP was pretrained partly on public skin datasets. Its sources do not say whether ISIC images
  were included, so overlap with our test images is possible and must be disclosed.

Results and analysis: [dermlip.md](dermlip.md).
