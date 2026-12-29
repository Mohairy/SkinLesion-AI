# PanDerm-Base: results and analysis (Omar Abouhussein)

AIS412, Team 04. This report records the PanDerm-Base experiments in `notebooks/PanDerm.ipynb` under the shared rules in `reports/protocol.md`.
The task is binary classification: **0 = benign** and **1 = malignant**. This is a course benchmark, not a medical tool.

## Model

PanDerm-Base is a dermatology vision foundation model (ViT-B/16) pretrained with self-supervised learning on large-scale clinical and dermoscopic skin images. We keep the image encoder frozen and train lightweight probes on its 768-dimensional image features.

- **Checkpoint:** `praveenprkollam/PanDerm-Weights`, revision `f1518936884b292cb224680547b94f326b5fcbb5`, file `panderm_bb_data6_checkpoint-499.pth` (config: `configs/panderm.yaml`).
- **License:** `CC-BY-NC-ND-4.0` (non-commercial research only; do not redistribute or modify the weights).
- **Architecture & loading:** Loaded with `strict=True` (0 missing, 0 unexpected keys) into `timm`'s `beit_base_patch16_224` (`use_abs_pos_emb=True`, `use_rel_pos_bias=False`, `use_shared_rel_pos_bias=False`, `init_values=1e-5`, `global_pool="token"`), giving `85,807,872` frozen parameters and `[B, 768]` embeddings.
- **Preprocessing & feature caching:** Deterministic evaluation transform (`Resize(256)` → `CenterCrop(224)` → `ToTensor()` → `Normalize(mean=[0.485, 0.456, 0.406], std=[0.228, 0.224, 0.225])`). No random augmentations are applied during frozen feature extraction. Features are cached per split by `image_id` and keyed by checkpoint revision, filename, and transform hash.
- **Feature scaling:** `StandardScaler` is fit on the `train` split only (`9,974` images) and applied unchanged to `val`, `test`, and `external`.

## Experiments

Both probes follow the shared defaults in `configs/base.yaml`: seed `42`, Cross-Entropy loss on 2 raw logits (column 0 = benign, column 1 = malignant), AdamW (`lr=1e-3`, `weight_decay=1e-2`), batch size `32`, max `15` epochs, early stopping patience `3` on validation macro F1, and fixed probability threshold `0.5`.

- **E1, linear probe:** `nn.Linear(768, 2)` (`1,538` trainable parameters). Best validation macro F1 at epoch 9; early stopped at epoch 12.
- **E2, MLP probe with dropout:** `Linear(768, 256) → GELU → Dropout(0.3) → Linear(256, 2)` (`197,378` trainable parameters). Best validation macro F1 at epoch 4; early stopped at epoch 7.

Validation was used for model selection only. `test` and `external` were scored once after settings were locked.

## Main results (seed 42, threshold 0.5)

| Model           | Split    | Macro F1 | Accuracy | Malignant recall | Specificity | ROC-AUC |
| --------------- | -------- | -------: | -------: | ---------------: | ----------: | ------: |
| E1 linear probe | val      |   0.9397 |   0.9397 |           0.9447 |      0.9346 |  0.9816 |
| E1 linear probe | test     |   0.9556 |   0.9556 |           0.9531 |      0.9580 |  0.9896 |
| E1 linear probe | external |   0.6661 |   0.6678 |           0.5042 |      0.9043 |  0.8112 |
| E2 MLP probe    | val      |   0.9616 |   0.9616 |           0.9728 |      0.9505 |  0.9941 |
| E2 MLP probe    | test     |   0.9752 |   0.9752 |           0.9813 |      0.9692 |  0.9961 |
| E2 MLP probe    | external |   0.6068 |   0.6143 |           0.4028 |      0.9202 |  0.7784 |

Split sizes: `val` = 2,138 (1,071 benign, 1,067 malignant), `test` = 2,138 (new patients from training hospitals), `external` = 4,783 (1,955 benign, 2,828 malignant from hospitals never seen in training).

## Findings

1. **The nonlinear MLP probe (E2) wins on known hospitals.** On `test`, E2 raises macro F1 from `0.9556` to `0.9752` and ROC-AUC from `0.9896` to `0.9961`.
2. **On unseen hospitals (`external`), the trend reverses.** E1 generalizes better than E2 across macro F1 (`0.6661` vs `0.6068`), malignant recall (`0.5042` vs `0.4028`), and ROC-AUC (`0.8112` vs `0.7784`). E2's macro F1 drops by `0.3684` from `test` to `external`, compared to `0.2895` for E1.
3. **Serious generalization warning.** Because most Skin2025 training hospitals supplied only one class (`reports/protocol.md`), the higher-capacity MLP head may rely more heavily on hospital-specific cues that do not transfer to unseen sites, though harder external images may also contribute and the two causes cannot be fully separated.
4. **High missed-cancer rate on `external`.** Specificity stays above `0.90` for both probes, but malignant recall falls to `0.5042` (E1, roughly half of external cancers missed) and `0.4028` (E2, roughly 60% missed). This model must not be used for clinical diagnosis.

## Efficiency

Measured end-to-end on a Google Colab NVIDIA L4 GPU (batch size 1, frozen PanDerm-Base encoder + feature standardization + E2 MLP head, 10 warm-up runs followed by 50 synchronized timed runs):

| Experiment  | Total parameters | Trainable parameters | End-to-end batch-1 latency (ms) |
| ----------- | ---------------: | -------------------: | ------------------------------: |
| E1 (Linear) |       85,809,410 |                1,538 |       ~6.51 (encoder-dominated) |
| E2 (MLP)    |       86,005,250 |              197,378 |                            6.51 |

Feature extraction with AMP (`batch_size=64`) on the same L4 GPU took ~15 s for `train` (9,974 images) and ~3 s each for `val` and `test` (2,138 images).

## Limitations

- **Hospital confound and external shift:** Most training hospitals supplied a single class; `external` hospitals also supplied one class each, and all external cancer photos are labelled "Anonymous".
- **Potential pretraining data overlap:** PanDerm was pretrained on large public and clinical dermatology collections. Overlap with ISIC-derived images in Skin2025 `test` or `external` cannot be ruled out and must be disclosed.
- **No known leakage (not "no leakage"):** 9,480 images in the shared split have no patient ID (`reports/protocol.md`).
- **Fixed threshold (`0.5`):** The decision threshold was kept at `0.5` per protocol and was not tuned after seeing validation or test results.
- **Early-split disclosure:** As documented in `reports/protocol.md`, some images now in `test` or `external` were part of early split-development checks before the final split was locked.
- **Run artifacts:** The executed notebook was run on Google Colab; to integrate with `scripts/evaluate.py` and team aggregation, export and commit `predictions_*.csv`, `metrics_*.json`, `confusion_*.png`, `history.csv`, and `run.json` under `experiments/runs/panderm_e1_seed42/` and `experiments/runs/panderm_e2_seed42/` (without committing `.pt` weights or `.npz` feature caches).

## Reproduce

Open and run `notebooks/PanDerm.ipynb` (uses `configs/base.yaml` and `configs/panderm.yaml`). Keep `run_final_eval = False` while checking validation, and flip to `True` once to evaluate locked models on `test` and `external`.

## Reference

Yan et al., "A multimodal vision foundation model for clinical dermatology", _Nature Medicine_, 2025.
