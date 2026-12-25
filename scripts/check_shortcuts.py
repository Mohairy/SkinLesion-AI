"""Can a model "cheat" on this dataset?

python -m scripts.check_shortcuts

Almost every hospital in Skin2025 gave only benign OR only malignant photos.
So a model can guess the label from the hospital's photo style, not from the lesion.

Part 1: predict the label WITHOUT looking at the lesion. A high score = the dataset has a shortcut.
Part 2: the scores of our models, to compare with part 1.

The fairest score is on the "external" split (hospitals that were never seen in training).
Only validation photos are used here, never test or external.
"""
import glob
import os

import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, recall_score, roc_auc_score

def load_table():
    manifest = pd.read_csv("data/manifest.csv")
    metadata = pd.read_csv("data/raw/skin2025_metadata.csv", low_memory=False)
    audit = pd.read_csv("data/processed/audit.csv")
    table = manifest.merge(metadata, left_on="image_id", right_on="isic_id")
    table = table.merge(audit, on="image_name")
    table["source_number"] = table["attribution"].astype("category").cat.codes
    return table


def score(name, labels, probabilities):
    predictions = (probabilities >= 0.5).astype(int)
    return {
        "name": name,
        "images": len(labels),
        "macro_f1": round(f1_score(labels, predictions, average="macro"), 3),
        "roc_auc": round(roc_auc_score(labels, probabilities), 3),
        "malignant_recall": round(recall_score(labels, predictions), 3),
        "specificity": round(recall_score(labels, predictions, pos_label=0), 3),
    }


def score_without_lesion(name, table, columns):
    """Train on simple facts about the photo. The lesion is never seen."""
    train = table[table["split"] == "train"]
    val = table[table["split"] == "val"]
    model = HistGradientBoostingClassifier(random_state=42)
    model.fit(train[columns], train["label"])
    return score(name, val["label"], model.predict_proba(val[columns])[:, 1])


def main():
    table = load_table()
    size = ["width", "height"]

    rows = [
        score_without_lesion("no lesion: hospital only", table, ["source_number"]),
        score_without_lesion("no lesion: photo size only", table, size),
        score_without_lesion("no lesion: hospital + size", table, ["source_number"] + size),
    ]
    for path in sorted(glob.glob("experiments/runs/*/predictions_val.csv")):
        results = pd.read_csv(path)
        name = os.path.basename(os.path.dirname(path))
        rows.append(score(name, results["label"], results["p_malignant"]))

    report = pd.DataFrame(rows)
    print(report.to_string(index=False))
    report.to_csv("experiments/shortcut_check_val.csv", index=False)


if __name__ == "__main__":
    main()
