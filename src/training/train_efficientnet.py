"""Training and evaluation helpers for EfficientNet-B0 E1/E2 experiments."""

import json
import os
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm

from src.data.dataset import load_manifest
from src.data.loaders import make_loader
from src.evaluation.metrics import compute_metrics, save_confusion_matrix, save_predictions
from src.models.efficientnet import build_efficientnet, count_parameters, set_backbone_trainable
from src.training.reproducibility import file_fingerprint, get_environment, set_seed


def _write_json(path, value):
    with open(path, "w", encoding="utf-8") as file:
        json.dump(value, file, indent=2)


def _read_json(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def make_optimizer(model, training_config):
    """Use the shared head/backbone learning rates and AdamW settings."""
    groups = [{"params": model.classifier.parameters(), "lr": training_config["head_lr"]}]
    backbone = [parameter for parameter in model.features.parameters() if parameter.requires_grad]
    if backbone:
        groups.append({"params": backbone, "lr": training_config["backbone_lr"]})
    return torch.optim.AdamW(groups, weight_decay=training_config["weight_decay"])


def _autocast(device):
    return torch.autocast(device_type=device.type, enabled=device.type == "cuda")


def train_one_epoch(model, loader, optimizer, loss_function, scaler, device, threshold, freeze_backbone):
    model.train()
    # Frozen EfficientNet features contain BatchNorm layers. Keep their running
    # statistics fixed as well as their weights during E1.
    if freeze_backbone:
        model.features.eval()

    total_loss = 0.0
    labels_all, probabilities_all = [], []
    for batch in tqdm(loader, desc="train", leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        optimizer.zero_grad(set_to_none=True)
        with _autocast(device):
            logits = model(images)
            loss = loss_function(logits, labels)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * labels.size(0)
        labels_all.extend(labels.detach().cpu().tolist())
        probabilities_all.extend(torch.softmax(logits.detach().float(), dim=1)[:, 1].cpu().tolist())

    metrics = compute_metrics(labels_all, probabilities_all, threshold)
    metrics["loss"] = total_loss / len(labels_all)
    return metrics


@torch.no_grad()
def evaluate(model, loader, loss_function, device, threshold):
    model.eval()
    total_loss = 0.0
    image_ids, labels_all, probabilities_all = [], [], []

    for batch in tqdm(loader, desc="evaluate", leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        logits = model(images).float()
        total_loss += loss_function(logits, labels).item() * labels.size(0)
        image_ids.extend(batch["image_id"])
        labels_all.extend(labels.cpu().tolist())
        probabilities_all.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())

    metrics = compute_metrics(labels_all, probabilities_all, threshold)
    metrics["loss"] = total_loss / len(labels_all)
    predictions = {
        "image_id": image_ids,
        "label": labels_all,
        "p_malignant": probabilities_all,
    }
    return metrics, predictions


def _settings(config, manifest_path):
    return {"config": config, "manifest_fingerprint": file_fingerprint(manifest_path)}


def _check_final_evaluation(folder, settings, split):
    metrics_val = os.path.join(folder, "metrics_val.json")
    run_path = os.path.join(folder, "run.json")
    if not os.path.exists(metrics_val) or not os.path.exists(run_path):
        raise SystemExit("Run and save validation results before using test/external.")
    if _read_json(run_path)["settings"] != settings:
        raise SystemExit("Configuration or manifest changed since validation. Do not score this split.")
    if os.path.exists(os.path.join(folder, f"metrics_{split}.json")):
        raise SystemExit(f"The {split} split was already evaluated for this run.")


def run(experiment, split, config):
    """Run E1 (frozen) or E2 (fine-tuned) on val, test, or external."""
    if experiment not in {"e1", "e2"}:
        raise ValueError("experiment must be 'e1' or 'e2'")
    if split not in {"val", "test", "external"}:
        raise ValueError("split must be val, test, or external")

    set_seed(config["seed"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    threshold = config["evaluation"]["threshold"]
    folder = os.path.join(config["output_dir"], f"efficientnet_{experiment}_seed{config['seed']}")
    os.makedirs(folder, exist_ok=True)

    manifest_path = config["data"]["manifest"]
    load_manifest(manifest_path)  # validates manifest and group-level split integrity
    settings = _settings(config, manifest_path)
    checkpoint_path = os.path.join(folder, "best.pt")

    if split == "val":
        if os.path.exists(os.path.join(folder, "metrics_test.json")) or os.path.exists(
            os.path.join(folder, "metrics_external.json")
        ):
            raise SystemExit("Final evaluation already happened. Use a new seed for another run.")
        if os.path.exists(os.path.join(folder, "run.json")):
            if _read_json(os.path.join(folder, "run.json"))["settings"] == settings:
                raise SystemExit("Validation run already exists. Use a new seed or remove the run folder intentionally.")
            raise SystemExit("Existing run used different settings. Use a new seed or output directory.")

        model = build_efficientnet(num_classes=config["model"]["num_classes"]).to(device)
        freeze_backbone = experiment == "e1"
        set_backbone_trainable(model, not freeze_backbone)
        optimizer = make_optimizer(model, config["training"])
        loss_function = nn.CrossEntropyLoss()
        amp_enabled = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
        train_loader = make_loader("train", config["training"]["batch_size"], config=config)
        val_loader = make_loader("val", config["training"]["batch_size"], config=config)

        history = []
        best_f1 = -1.0
        epochs_without_improvement = 0
        torch.cuda.reset_peak_memory_stats(device) if amp_enabled else None
        start = time.perf_counter()

        for epoch in range(1, config["training"]["max_epochs"] + 1):
            train_metrics = train_one_epoch(
                model, train_loader, optimizer, loss_function, scaler, device, threshold, freeze_backbone
            )
            val_metrics, _ = evaluate(model, val_loader, loss_function, device, threshold)
            row = {"epoch": epoch}
            for name in ["loss", "macro_f1", "accuracy", "malignant_recall", "specificity", "roc_auc"]:
                row[f"train_{name}"] = train_metrics[name]
                row[f"val_{name}"] = val_metrics[name]
            history.append(row)
            pd.DataFrame(history).to_csv(os.path.join(folder, "history.csv"), index=False)
            print(
                f"epoch {epoch:2d} | loss {train_metrics['loss']:.4f} / {val_metrics['loss']:.4f} | "
                f"macro F1 {train_metrics['macro_f1']:.4f} / {val_metrics['macro_f1']:.4f} (train / val)"
            )

            if val_metrics["macro_f1"] > best_f1:
                best_f1 = val_metrics["macro_f1"]
                epochs_without_improvement = 0
                torch.save(model.state_dict(), checkpoint_path)
            else:
                epochs_without_improvement += 1
                if epochs_without_improvement >= config["training"]["patience"]:
                    print("Early stopping")
                    break

        elapsed_minutes = (time.perf_counter() - start) / 60
        peak_memory_gb = torch.cuda.max_memory_allocated(device) / 1024**3 if amp_enabled else 0.0
        model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
        metrics, predictions = evaluate(model, val_loader, loss_function, device, threshold)
        save_predictions(
            os.path.join(folder, "predictions_val.csv"), predictions["image_id"],
            predictions["label"], predictions["p_malignant"], threshold,
        )
        metrics.pop("loss")
        _write_json(os.path.join(folder, "metrics_val.json"), metrics)
        save_confusion_matrix(metrics, os.path.join(folder, "confusion_val.png"), f"EfficientNet-B0 {experiment} (val)")
        _write_json(os.path.join(folder, "run.json"), {
            "settings": settings,
            "mode": "supervised",
            "weights": config["model"]["weights"],
            "freeze_backbone": freeze_backbone,
            "total_parameters": count_parameters(model),
            "trainable_parameters": count_parameters(model, trainable_only=True),
            "training_minutes": round(elapsed_minutes, 2),
            "peak_gpu_memory_gb": round(peak_memory_gb, 2),
            "environment": get_environment(),
        })
        print(f"Best validation macro F1: {best_f1:.4f}")
        return metrics

    _check_final_evaluation(folder, settings, split)
    model = build_efficientnet(num_classes=config["model"]["num_classes"]).to(device)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device, weights_only=True))
    loss_function = nn.CrossEntropyLoss()
    loader = make_loader(split, config["training"]["batch_size"], config=config)
    metrics, predictions = evaluate(model, loader, loss_function, device, threshold)
    save_predictions(
        os.path.join(folder, f"predictions_{split}.csv"), predictions["image_id"],
        predictions["label"], predictions["p_malignant"], threshold,
    )
    metrics.pop("loss")
    _write_json(os.path.join(folder, f"metrics_{split}.json"), metrics)
    save_confusion_matrix(metrics, os.path.join(folder, f"confusion_{split}.png"), f"EfficientNet-B0 {experiment} ({split})")
    return metrics
