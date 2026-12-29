# EfficientNet-B0

AIS412, Team 04. This report records the EfficientNet-B0 experiments in `notebooks/efficientnet_b0.ipynb`.
The task is binary classification: class 0 = benign and class 1 = malignant. This is a course benchmark, not a medical tool.

## Implementation

- Backbone: torchvision EfficientNet-B0 with ImageNet-1K pretrained weights.
- Input: the shared pipeline's 224 x 224 RGB tensors and ImageNet normalization.
- Head: replace the original classifier with `Linear(1280, 2)`.
- Loss: cross entropy on the two raw class logits.
- Optimizer: AdamW, using the shared `head_lr`, `backbone_lr`, and `weight_decay` settings.
- Selection: best validation macro F1, with the shared early-stopping patience.
- E1: freeze `features`; train only the new classifier. Keep the frozen feature extractor in evaluation mode so its BatchNorm running statistics do not update.
- E2: unfreeze the feature extractor and classifier; start from a fresh ImageNet initialization, not the E1 checkpoint.
- Predictions use softmax column 1 as the malignant probability and the shared threshold of 0.5.

The model implementation is in `src/models/efficientnet.py`; training/evaluation helpers are in `src/training/train_efficientnet.py`; the command-line entry point is `scripts/run_efficientnet.py`.

## Validation results — seed 42

| Metric | E1: frozen | E2: fine-tuned |
|---|---:|---:|
| Accuracy | 0.9111 | 0.9668 |
| Precision (malignant) | 0.8968 | 0.9646 |
| Malignant recall | 0.9288 | 0.9691 |
| Macro F1 | 0.9111 | 0.9668 |
| ROC-AUC | 0.9637 | 0.9959 |
| Specificity | 0.8936 | 0.9645 |
| Balanced accuracy | 0.9112 | 0.9668 |
| Trainable parameters | 2,562 | 4,010,110 |

Validation set size: 2,138 images (1,071 benign and 1,067 malignant).

## Validation stability across three seeds

| Experiment | Macro F1 mean | Macro F1 std | Malignant recall mean | Specificity mean | ROC-AUC mean |
|---|---:|---:|---:|---:|---:|
| E1 | 0.9082 | 0.0033 | 0.9225 | 0.8939 | 0.9606 |
| E2 | 0.9684 | 0.0027 | 0.9700 | 0.9667 | 0.9956 |

Seeds: 42, 123, and 2026. E2 outperformed E1 on these validation runs. These are repeated validation experiments, not independent external validation.

## Locked test and external results — seed 42

| Metric | E1 test | E1 external | E2 test | E2 external |
|---|---:|---:|---:|---:|
| Accuracy | 0.9172 | 0.6665 | 0.9799 | 0.6249 |
| Macro F1 | 0.9172 | 0.6663 | 0.9799 | 0.6185 |
| Malignant precision | 0.8987 | 0.7957 | 0.9830 | 0.8876 |
| Malignant recall | 0.9400 | 0.5866 | 0.9766 | 0.4187 |
| Specificity | 0.8945 | 0.7821 | 0.9233 | 0.9233 |
| ROC-AUC | 0.9719 | 0.7628 | 0.9966 | 0.7923 |

The external results are substantially worse than the internal test results. In particular, E2's external malignant recall falls to 0.4187, despite its 0.8876 malignant precision. This is a serious generalization warning: a high internal test score does not imply reliable performance on images from new hospitals. Do not describe this model as clinically validated.

## Shortcut diagnostic

On the validation set, masking the four corners changed E1 macro F1 from 0.9111 to 0.8994, while E2 fell from 0.9668 to 0.6639. Hiding the central region reduced E2 macro F1 to 0.5496. These masking experiments are diagnostic rather than causal proof, but they raise concern that E2 may rely on image context/corners as well as lesion content. Grad-CAM inspection in the notebook also shows corner/edge activation in some cases. There are no lesion masks, so these visualizations cannot establish what the model has learned.

## Efficiency

Measured on a Tesla T4, batch size 1, full precision, 20 warm-up runs followed by 200 timed runs:

| Experiment | Total parameters | Trainable parameters | Median latency (ms) | P95 latency (ms) |
|---|---:|---:|---:|---:|
| E1 | 4,010,110 | 2,562 | 10.50 | 15.03 |
| E2 | 4,010,110 | 4,010,110 | 10.94 | 14.93 |

## Limitations

- The external performance gap is large and must be emphasized in the team comparison.
- The dataset has hospital/class distribution limitations described in `reports/protocol.md`; scores may reflect acquisition-site differences.
- Grad-CAM is qualitative and no lesion segmentation masks are available.
- Validation was used for model selection and is therefore not an unbiased final estimate.
- These results describe one recorded notebook run; rerunning with a different software/GPU environment may produce small numerical differences.
