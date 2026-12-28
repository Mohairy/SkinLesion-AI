"""Look closer at the finished DermLIP results. Nothing is trained or chosen here.

python -m scripts.analyze_dermlip
"""
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

RUNS = {"E1": "dermlip_e1_seed42", "E2": "dermlip_e2_seed42"}
REPEATS = 1000


def load_results(run, split):
    results = pd.read_csv(f"experiments/runs/{run}/predictions_{split}.csv")
    manifest = pd.read_csv("data/manifest.csv")[["image_id", "group_id"]]
    metadata = pd.read_csv("data/raw/skin2025_metadata.csv", low_memory=False)
    metadata = metadata[["isic_id", "diagnosis_3"]].rename(columns={"isic_id": "image_id"})
    return results.merge(manifest, on="image_id").merge(metadata, on="image_id")


def get_ranges(tables):
    """95% ranges: draw patients (groups) again and again and see how much each score moves.

    Both models get the same patients each time, so their difference can be measured too.
    """
    random = np.random.default_rng(42)
    rows_of_group = list(tables["E1"].groupby("group_id").indices.values())
    scores = []
    for _ in range(REPEATS):
        chosen = random.integers(0, len(rows_of_group), len(rows_of_group))
        rows = np.concatenate([rows_of_group[i] for i in chosen])
        row = {}
        for name, table in tables.items():
            label = table["label"].to_numpy()[rows]
            row[name + " macro F1"] = f1_score(label, table["prediction"].to_numpy()[rows], average="macro")
            row[name + " ROC-AUC"] = roc_auc_score(label, table["p_malignant"].to_numpy()[rows])
        row["E2 - E1 macro F1"] = row["E2 macro F1"] - row["E1 macro F1"]
        row["E2 - E1 ROC-AUC"] = row["E2 ROC-AUC"] - row["E1 ROC-AUC"]
        scores.append(row)
    return pd.DataFrame(scores).quantile([0.025, 0.975]).T


def main():
    for split in ["test", "external"]:
        tables = {name: load_results(run, split) for name, run in RUNS.items()}
        assert tables["E1"]["image_id"].equals(tables["E2"]["image_id"])

        print(f"\n===== {split}: 95% ranges")
        print(get_ranges(tables).round(3).to_string())

        report = tables["E1"].groupby(["label", "diagnosis_3"]).size().to_frame("images")
        for name, table in tables.items():
            correct = table["label"] == table["prediction"]
            report[name + " correct"] = correct.groupby([table["label"], table["diagnosis_3"]]).mean().round(3)
        print(report[report["images"] >= 20].to_string())


if __name__ == "__main__":
    main()
