"""Run the DermLIP experiments.

python -m scripts.run_dermlip --experiment e1                 zero-shot, on validation
python -m scripts.run_dermlip --experiment e2                 linear probe, on validation
python -m scripts.run_dermlip --experiment e1 --split test      final test (one time only)
python -m scripts.run_dermlip --experiment e1 --split external  final test on new hospitals (one time only)
"""
import argparse
import json
import os

import pandas as pd
import torch
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
                             roc_auc_score)

from src.data.dataset import load_manifest
from src.data.embeddings import get_features
from src.models.dermlip import LinearProbe, ZeroShotHead, encode_classes, load_dermlip, load_prompts
from src.training.reproducibility import file_fingerprint, get_environment, set_seed
from src.training.train_probe import get_probabilities, train_probe
from src.utils.config import load_config


def calculate_metrics(labels, predictions, probabilities):
    tn, fp, fn, tp = confusion_matrix(labels, predictions, labels=[0, 1]).ravel()
    return {
        "number_of_images": len(labels),
        "macro_f1": f1_score(labels, predictions, average="macro"),
        "accuracy": accuracy_score(labels, predictions),
        "balanced_accuracy": balanced_accuracy_score(labels, predictions),
        "malignant_recall": float(tp / (tp + fn)),  # cancers that we caught
        "specificity": float(tn / (tn + fp)),       # benign lesions that we cleared
        "roc_auc": roc_auc_score(labels, probabilities),
        "true_benign": int(tn),
        "false_alarm": int(fp),
        "missed_cancer": int(fn),
        "caught_cancer": int(tp),
    }


def save_json(path, data):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def read_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def check_final_test_is_allowed(folder, settings, split):
    """test and external are used one time each, with exactly the settings used in validation."""
    if not os.path.exists(folder + "/metrics_val.json"):
        raise SystemExit("Run validation first.")
    if read_json(folder + "/run.json")["settings"] != settings:
        raise SystemExit("Settings, prompts or splits changed. Run validation again.")
    if os.path.exists(f"{folder}/metrics_{split}.json"):
        raise SystemExit(f"The {split} set was already used for this run.")


def run(experiment, split, config):
    set_seed(config["seed"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    threshold = config["evaluation"]["threshold"]
    folder = f"{config['output_dir']}/dermlip_{experiment}_seed{config['seed']}"

    manifest_path = config["data"]["manifest"]
    manifest = load_manifest(manifest_path)
    fingerprint = file_fingerprint(manifest_path)
    prompts = load_prompts(config["model"]["prompts"])
    settings = {"config": config, "prompts": prompts, "manifest_fingerprint": fingerprint}

    if split != "val":
        check_final_test_is_allowed(folder, settings, split)
    elif os.path.exists(folder + "/metrics_test.json") or os.path.exists(folder + "/metrics_external.json"):
        raise SystemExit("This run is finished (final test already used). Use a new seed or folder.")
    os.makedirs(folder, exist_ok=True)

    # Load the model and get the image features
    clip_model, transform, tokenizer = load_dermlip(
        config["model"]["repo_id"], config["model"]["revision"], device
    )
    features, labels, image_ids = get_features(
        clip_model, transform, manifest, split, config, device
    )

    # Build the head: text comparison (e1) or trained layer (e2)
    if experiment == "e1":
        class_vectors = encode_classes(clip_model, tokenizer, prompts, device)
        scale = clip_model.logit_scale.exp().item()
        head = ZeroShotHead(class_vectors, scale).to(device)
    else:
        head = LinearProbe(features.shape[1]).to(device)
        if split == "val":
            train_features, train_labels, _ = get_features(
                clip_model, transform, manifest, "train", config, device
            )
            head.set_scaling(train_features)
            history = train_probe(
                head, train_features, train_labels, features, labels, config["training"], threshold
            )
            pd.DataFrame(history).to_csv(folder + "/history.csv", index=False)
            torch.save(head.state_dict(), folder + "/head.pt")
        else:
            head.load_state_dict(torch.load(folder + "/head.pt", map_location=device))

    # Predict and measure
    probabilities = get_probabilities(head, features).cpu().numpy()
    predictions = (probabilities >= threshold).astype(int)
    labels = labels.cpu().numpy()
    metrics = calculate_metrics(labels, predictions, probabilities)

    # Save everything
    results = pd.DataFrame({
        "image_id": image_ids,
        "label": labels,
        "p_malignant": probabilities,
        "prediction": predictions,
    })
    results.to_csv(f"{folder}/predictions_{split}.csv", index=False)
    if split == "val":
        save_json(folder + "/run.json", {
            "settings": settings,
            "mode": "zero-shot" if experiment == "e1" else "supervised",
            "trainable_parameters": sum(p.numel() for p in head.parameters()),
            "input_transform": str(transform),
            "environment": get_environment(),
        })
    save_json(f"{folder}/metrics_{split}.json", metrics)
    print(json.dumps(metrics, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", choices=["e1", "e2"], required=True)
    parser.add_argument("--split", choices=["val", "test", "external"], default="val")
    parser.add_argument("--config", default="configs/dermlip.yaml")
    parser.add_argument("--seed", type=int)
    arguments = parser.parse_args()

    main_config = load_config(arguments.config)
    if arguments.seed is not None:
        main_config["seed"] = arguments.seed
    run(arguments.experiment, arguments.split, main_config)
