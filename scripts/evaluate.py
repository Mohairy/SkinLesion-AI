import argparse
import json
import os

from src.evaluation.metrics import compute_metrics, load_predictions, save_confusion_matrix


def evaluate_run(run_dir, split, threshold=0.5):
    pred_path = os.path.join(run_dir, f"predictions_{split}.csv")
    df = load_predictions(pred_path)
    metrics = compute_metrics(df["label"], df["p_malignant"], threshold=threshold)

    metrics_path = os.path.join(run_dir, f"metrics_{split}.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    run_name = os.path.basename(os.path.normpath(run_dir))
    cm_path = os.path.join(run_dir, f"confusion_{split}.png")
    save_confusion_matrix(metrics, cm_path, title=f"{run_name} ({split})")
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--split", choices=["val", "test", "external"], default="val")
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    metrics = evaluate_run(args.run_dir, args.split, threshold=args.threshold)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
