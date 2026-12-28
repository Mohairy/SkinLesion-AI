# DermLIP: results and analysis (Mohanad Hesham Elbehairy)

## Model
DermLIP is a vision-language model for dermatology. It was pretrained on the Derm1M image-text dataset (about 400,000 skin
images). It has an image encoder (ViT-B/16) and a text encoder. A photo and a sentence that match get similar feature vectors.
We use the released checkpoint `redlessone/DermLIP_ViT-B-16` and never change its weights.

## Experiments
- **E1, zero-shot.** Each class has 12 fixed sentences, for example "This is a dermoscopic image of a malignant skin lesion".
  The sentence vectors of a class are normalised and averaged. A photo gets the class with the higher cosine similarity.
  Nothing is trained on our data.
- **E2, linear probe.** The image encoder is frozen. One linear layer (1,026 trainable parameters) is trained on the image
  features of the training photos.

**Why does E2 not use text?** The linear layer learns the border between the two classes directly from the labels of the
training photos. At prediction time it only needs the image features, so the text encoder is not used.

## Main results (seed 42, threshold 0.5)
| Model | Split | Macro F1 | Accuracy | Malignant recall | Specificity | ROC-AUC |
|---|---|---|---|---|---|---|
| E1 zero-shot | val | 0.775 | 0.780 | 0.643 | 0.916 | 0.886 |
| E1 zero-shot | test | 0.770 | 0.777 | 0.607 | 0.946 | 0.890 |
| E1 zero-shot | external | 0.637 | 0.642 | 0.445 | 0.926 | 0.832 |
| E2 linear probe | val | 0.950 | 0.950 | 0.957 | 0.944 | 0.987 |
| E2 linear probe | test | 0.965 | 0.965 | 0.967 | 0.964 | 0.990 |
| E2 linear probe | external | 0.648 | 0.651 | 0.472 | 0.908 | 0.813 |

`test` = new patients from hospitals in the training set. `external` = hospitals never seen in training.

**E2 with three seeds (42, 123, 2026):** test macro F1 0.965, 0.963, 0.963. External macro F1 0.648, 0.687, 0.666.

**95% ranges** (bootstrap over patient groups, seed 42):
| | E1 | E2 | E2 minus E1 |
|---|---|---|---|
| Macro F1, test | 0.740 to 0.797 | 0.956 to 0.973 | +0.169 to +0.224 |
| Macro F1, external | 0.615 to 0.658 | 0.628 to 0.667 | -0.009 to +0.031 |

## Findings
1. **On known hospitals, training helps a lot.** E2 is clearly better than E1 on `test`.
2. **On new hospitals, the advantage almost disappears.** With seed 42 the difference in macro F1 is not clear, because the
   95% range includes zero. The other two seeds are a little higher, so any real gain is small.
3. **The same disease is missed at new hospitals.** E2 finds 98.5% of basal cell carcinomas on `test` but 44.0% on `external`.
4. **Two causes are likely, and we cannot fully separate them.**
   - E2 probably learned hospital style, because most hospitals in Skin2025 supplied only one class.
   - The external photos are also harder. E1 never trained on our data, and its ROC-AUC still falls from 0.890 to 0.832.
     The fall of E2 is about three times larger (0.990 to 0.813).
5. **Most errors on `external` are missed cancers.** E2 misses 1,492 of 2,828 (53%). This model must not be used for diagnosis.

## Limitations
- Each external hospital also supplied only one class, and all external cancer photos are labelled "Anonymous".
- DermLIP was pretrained partly on public skin datasets. ISIC photos may be included, so overlap with our test photos is possible.
- 9,480 photos have no patient ID, so we can only say "no known leakage".
- Before the final split existed, some photos that are now in `test` or `external` were scored during development. See
  `reports/protocol.md`.
- The threshold is fixed at 0.5. We did not adjust it after seeing the results.

## Reproduce
```
python -m scripts.run_dermlip --experiment e1
python -m scripts.run_dermlip --experiment e2 --seed 42
python -m scripts.analyze_dermlip
```
The final scores are in `experiments/runs/dermlip_*`. The script refuses to score `test` or `external` twice.

## Reference
Yan et al., "Derm1M: A Million-scale Vision-Language Dataset Aligned with Clinical Ontology Knowledge for Dermatology", ICCV 2025.
