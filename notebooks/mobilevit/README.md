# MobileViT-S Experiments (`notebooks/mobilevit/`)

Notebooks:
- `mobilevnit.ipynb` — Data exploration, **E1 (Frozen)**, and **E2 (Standard Fine-Tuning)**
- `mobilevit_e3.ipynb` — **E3 (Data Augmentation + Biased CNN)**, **AdaBN**, and **Thresholding**

## Experiment Summary

- **E1 (Frozen Baseline):** Trains only the 2-class head on a frozen MobileViT-S backbone to establish baseline features.
- **E2 (Standard Fine-Tuning):** Unfreezes the backbone for standard fine-tuning, exposing severe overfitting to training hospital shortcuts.
- **E3 (Debiased Training):** Combines strong data augmentation with a tiny biased CNN that down-weights easy shortcut images.
- **AdaBN (Test-Time Adaptation):** Recalibrates BatchNorm statistics on unseen hospital images without labels to fix domain shift.
- **Thresholding (Val-Calibrated `0.192`):** Tunes the decision threshold on validation probabilities to boost malignant recall without losing balance.

## Results

| Experiment | Split | Macro F1 | Accuracy | Malignant Recall | ROC-AUC |
|---|---|---:|---:|---:|---:|
| **E1 (Frozen)** | Train | 0.8985 | 0.8985 | 0.8925 | 0.9588 |
| | Val | 0.9026 | 0.9027 | 0.9428 | 0.9579 |
| | Test | 0.8993 | 0.8994 | 0.9325 | 0.9655 |
| | **External** | **0.6136** | **0.6143** | **0.4844** | **0.7109** |
| **E2 (Fine-Tuned)** | Train | 0.9884 | 0.9884 | 0.9948 | 0.9991 |
| | Val | 0.9687 | 0.9687 | 0.9794 | 0.9956 |
| | Test | 0.9724 | 0.9724 | 0.9822 | 0.9967 |
| | **External** | **0.6060** | **0.6122** | **0.4116** | **0.7659** |
| **E3 (Augs + Biased CNN)** | Train | 0.9188 | 0.9190 | 0.9648 | 0.9706 |
| | Val | 0.9312 | 0.9312 | 0.9560 | 0.9791 |
| | Test | 0.9335 | 0.9336 | 0.9597 | 0.9812 |
| | **External (no AdaBN)** | **0.6938** | **0.6943** | **0.5513** | **0.8551** |
| **E3 + AdaBN** | **External (thr = 0.50)** | **0.7918** | **0.7936** | **0.7511** | **0.8951** |
| **E3 + AdaBN + Threshold** | **External (thr = 0.192)** | **0.8050** | **0.8104** | **0.8260** | **0.8952** |

*(Benign specificity on External: `0.8552` at threshold `0.50` → `0.7877` at threshold `0.192`.)*
