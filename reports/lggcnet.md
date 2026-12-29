# LGGC-Net

AIS412, Team 04. Experiments and plots are in `notebooks/LGGCNet.ipynb`. This is a course benchmark, not a medical tool.

## Model
LGGC-Net (Sarker, Kabir, Hossain, *Scientific Reports* 16:17790, 2026, [doi](https://doi.org/10.1038/s41598-026-48724-8)) is a
small CNN with Local, Global Graph and Color attention, trained from scratch. We wrote it in PyTorch from the paper and the
[official Keras code](https://github.com/aminur-sarker6232/Skin-Lesion-Analysis-Using-CNNs), so the MobileNetV3 fallback was not needed.

- **Check:** with the paper's single output, our model has 0.812 M parameters, and 0.358 M without attention. Both are the same as in the paper.
- The paper's text shows 3x3 convolutions in blocks 2-5, but the official code uses 1x1. Only 1x1 gives the paper's parameter count, so we use 1x1.
- **E1:** the complete model. **E2:** the same model without **graph attention**, with the same start weights for all shared layers.
  We chose this before training: in the paper's Table 3, removing it lowers accuracy the most (0.8805 to 0.8473).

## Training
Shared settings from `configs/base.yaml`: AdamW, learning rate 1e-3 for all layers (nothing is pretrained), weight decay 0.01, batch 32,
at most 15 epochs, patience 3, seed 42, mixed precision. Pixels are scaled to 0-1, like in the paper. No setting was tuned.

| | Parameters | Best epoch | Epochs run | Training minutes (RTX 2050) | Latency, batch 1 (ms) |
|---|---:|---:|---:|---:|---:|
| E1 | 808,070 | 3 | 6 | 25.3 | 7.8 |
| E2 | 545,510 | 6 | 9 | 22.0 | 4.9 |

The training engine `src/training/trainer.py` works with any model that follows the team contract. It has early stopping, saves the best
checkpoint, and continues after a crash with exactly the same result.

## Results (seed 42, threshold 0.5)
| Split | Model | Macro F1 | Accuracy | Balanced acc. | Malignant recall | Specificity | ROC-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| val | E1 | 0.9097 | 0.9097 | 0.9097 | 0.8988 | 0.9206 | 0.9636 |
| val | E2 | 0.9125 | 0.9125 | 0.9126 | 0.9353 | 0.8898 | 0.9679 |
| test | E1 | 0.9185 | 0.9186 | 0.9186 | 0.8885 | 0.9486 | 0.9756 |
| test | E2 | 0.9242 | 0.9242 | 0.9242 | 0.9344 | 0.9141 | 0.9761 |
| external | E1 | 0.4425 | 0.4859 | 0.5553 | 0.1750 | 0.9355 | 0.7664 |
| external | E2 | 0.6091 | 0.6115 | 0.6477 | 0.4498 | 0.8455 | 0.7692 |

## Ablation: E1 minus E2 in macro F1
95% range from 1,000 bootstrap repeats; images of one patient group stay together.

| Split | E1 - E2 | 95% range |
|---|---:|---|
| val | -0.003 | -0.018 to 0.012 |
| test | -0.006 | -0.017 to 0.007 |
| external | -0.167 | -0.181 to -0.152 |

- On val and test there is no real difference. Graph attention is 32% of the parameters but gave no better score here.
- On external E2 is better, but the ROC-AUC is almost equal. E1 mostly gives too low cancer probabilities on new hospitals.
  We did not change the threshold, because that would be tuning on external data.

## Where do the models look?
- **Grad-CAM** (mean of 100 test images per class): for malignant images the corners are bright, most of all in E1.
- **Hiding a part of the validation images** (macro F1):

| Hidden | E1 | E2 |
|---|---:|---:|
| nothing | 0.909 | 0.912 |
| corners | 0.876 | 0.903 |
| centre | 0.887 | 0.869 |

Both models still work well without the centre of the image, so they use a lot of information from around the lesion.
This fits the drop on external. Heatmaps are not proof, and we have no lesion outlines.

## Limitations
- Almost every hospital has only one class (see [protocol.md](protocol.md)), so high test scores do not prove that a model sees cancer.
- One seed. E2's validation score also changed a lot between epochs (0.91 in epoch 6, 0.65 in epoch 8).
- E2 is a smaller model, so a difference can come from its size and not only from graph attention.
- Our settings and split differ from the paper (Adam, 1e-4, batch 64, up to 50 epochs), so our scores cannot be compared with its 88.05%.
- BatchNorm uses momentum 0.1 (PyTorch) and the model has 2 outputs instead of 1.

## Run it
```
python -m scripts.run_lggcnet --experiment e1      # and e2. Add --num-workers 0 if memory is short
```
Checkpoints are in `experiments/runs/lggcnet_e1_seed42/best.pt` and `lggcnet_e2_seed42/best.pt`. Git ignores `.pt` files, so share them separately.
