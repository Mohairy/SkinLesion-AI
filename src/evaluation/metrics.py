import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
)

PREDICTION_COLUMNS = ["image_id", "label", "p_malignant", "prediction"]


def compute_metrics(labels, probabilities, threshold=0.5):
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    pred = (p >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "number_of_images": int(len(y)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "malignant_recall": float(tp / (tp + fn)) if (tp + fn) > 0 else 0.0,
        "specificity": float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0,
        "roc_auc": float(roc_auc_score(y, p)),
        "true_benign": int(tn),
        "false_alarm": int(fp),
        "missed_cancer": int(fn),
        "caught_cancer": int(tp),
    }


def save_predictions(path, image_ids, labels, probabilities, threshold=0.5):
    y = np.asarray(labels, dtype=int)
    p = np.asarray(probabilities, dtype=float)
    pred = (p >= threshold).astype(int)

    df = pd.DataFrame({
        "image_id": list(image_ids),
        "label": y,
        "p_malignant": p,
        "prediction": pred,
    })
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)
    return df


def load_predictions(path):
    df = pd.read_csv(path)
    missing = [c for c in PREDICTION_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} is missing columns: {missing}")
    return df


def save_confusion_matrix(metrics, path, title="Confusion Matrix"):
    cm = np.array([
        [metrics["true_benign"], metrics["false_alarm"]],
        [metrics["missed_cancer"], metrics["caught_cancer"]],
    ])
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    fig, ax = plt.subplots(figsize=(4.2, 3.8))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Benign (0)", "Malignant (1)"])
    ax.set_yticks([0, 1], labels=["Benign (0)", "Malignant (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)

    cutoff = cm.max() / 2
    for i in range(2):
        for j in range(2):
            color = "white" if cm[i, j] > cutoff else "black"
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=12, fontweight="bold")

    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
