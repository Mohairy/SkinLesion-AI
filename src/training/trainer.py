"""The shared training engine: training loop, early stopping, checkpoint saving and resuming.

It works with every model that follows the team contract: images [B, 3, H, W] -> scores [B, 2].

    history = fit(model, train_loader, val_loader, optimizer, config, "experiments/runs/my_run", device)
    load_checkpoint("experiments/runs/my_run/best.pt", model)
    predictions = predict(model, val_loader, device)
"""
import os
import time

import pandas as pd
import torch
from torch import nn
from tqdm.auto import tqdm

from src.evaluation.metrics import compute_metrics

HISTORY_METRICS = ["loss", "macro_f1", "accuracy", "malignant_recall", "specificity", "roc_auc"]


class EarlyStopping:
    """Remember the best score, and say when to stop."""

    def __init__(self, patience):
        self.patience = patience
        self.best_score = float("-inf")
        self.best_epoch = 0
        self.bad_epochs = 0

    def update(self, score, epoch):
        """Give the new score. Returns True if it is the best one so far."""
        if score > self.best_score:
            self.best_score = score
            self.best_epoch = epoch
            self.bad_epochs = 0
            return True
        self.bad_epochs += 1
        return False

    @property
    def should_stop(self):
        return self.bad_epochs >= self.patience


def save_checkpoint(path, model, epoch, score):
    """Write to a temporary file first, so a crash never leaves a half-written checkpoint."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"model": model.state_dict(), "epoch": epoch, "val_macro_f1": float(score)}, path + ".part")
    os.replace(path + ".part", path)


def load_checkpoint(path, model):
    """Put the saved weights in the model. Returns the epoch and the validation score."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(checkpoint["model"])
    return {"epoch": checkpoint["epoch"], "val_macro_f1": checkpoint["val_macro_f1"]}


def save_progress(path, model, optimizer, scaler, stopper, history, train_loader, settings):
    """Save everything needed to continue after a crash, also the state of the random numbers."""
    generator = getattr(train_loader, "generator", None)
    torch.save({
        "model": model.state_dict(), "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
        "stopper": vars(stopper), "history": history, "settings": settings,
        "random_cpu": torch.get_rng_state(), "random_gpu": torch.cuda.get_rng_state_all(),
        "random_order": generator.get_state() if generator is not None else None,
    }, path + ".part")
    os.replace(path + ".part", path)


def load_progress(path, model, optimizer, scaler, stopper, train_loader, settings):
    """Go back to the end of the last finished epoch. Returns the history."""
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved["settings"] != settings:
        raise RuntimeError(f"{path} was made with other settings. Use a new folder.")
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    scaler.load_state_dict(saved["scaler"])
    vars(stopper).update(saved["stopper"])
    torch.set_rng_state(saved["random_cpu"])
    if saved["random_gpu"]:
        torch.cuda.set_rng_state_all(saved["random_gpu"])
    if saved["random_order"] is not None:
        train_loader.generator.set_state(saved["random_order"])
    return saved["history"]


def use_amp(device):
    """Mixed precision is faster and uses less memory, but only on an NVIDIA GPU."""
    return torch.autocast(device_type=device.type, enabled=device.type == "cuda")


def train_one_epoch(model, loader, optimizer, scaler, loss_function, device, threshold):
    model.train()
    total_loss, labels_seen, probabilities = 0.0, [], []

    for batch in tqdm(loader, desc="train", leave=False):
        images, labels = batch["image"].to(device), batch["label"].to(device)

        with use_amp(device):                       # 1. forward pass
            scores = model(images)
            loss = loss_function(scores, labels)    # 2. how wrong are we?
        if not torch.isfinite(loss):
            raise RuntimeError("the loss is not a normal number any more; training stopped")
        optimizer.zero_grad(set_to_none=True)       # 3. forget the old gradients
        scaler.scale(loss).backward()               # 4. new gradients
        scaler.step(optimizer)                      # 5. change the weights
        scaler.update()

        total_loss += loss.item() * len(labels)
        labels_seen += labels.tolist()
        probabilities += torch.softmax(scores.detach().float(), dim=1)[:, 1].tolist()

    metrics = compute_metrics(labels_seen, probabilities, threshold)
    metrics["loss"] = total_loss / len(labels_seen)
    return metrics


@torch.no_grad()
def predict(model, loader, device):
    """Score every image once. Returns ids, labels, p_malignant and the mean loss."""
    model.eval()
    loss_function = nn.CrossEntropyLoss(reduction="sum")
    result: dict = {"image_id": [], "label": [], "p_malignant": []}
    total_loss = 0.0

    for batch in tqdm(loader, desc="predict", leave=False):
        with use_amp(device):
            scores = model(batch["image"].to(device))
        scores = scores.float()
        total_loss += loss_function(scores, batch["label"].to(device)).item()
        result["image_id"] += list(batch["image_id"])
        result["label"] += batch["label"].tolist()
        result["p_malignant"] += torch.softmax(scores, dim=1)[:, 1].tolist()

    result["loss"] = total_loss / len(result["label"])
    return result


def fit(model, train_loader, val_loader, optimizer, config, folder, device):
    """Train until validation macro F1 stops improving. The best model is saved in folder/best.pt.

    After every epoch the progress is saved in folder/last.pt. If training crashes, call fit again
    in the same way: it continues after the last finished epoch and gives the same result.
    """
    os.makedirs(folder, exist_ok=True)
    settings, threshold = config["training"], config["evaluation"]["threshold"]
    loss_function = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    stopper = EarlyStopping(settings["patience"])
    history = []

    progress_path = os.path.join(folder, "last.pt")
    if os.path.exists(progress_path):
        history = load_progress(progress_path, model, optimizer, scaler, stopper, train_loader, settings)
        print(f"Continuing after epoch {len(history)}", flush=True)

    for epoch in range(len(history) + 1, settings["max_epochs"] + 1):
        if stopper.should_stop:
            print(f"Early stopping. Best epoch: {stopper.best_epoch}")
            break
        start = time.perf_counter()
        train = train_one_epoch(model, train_loader, optimizer, scaler, loss_function, device, threshold)
        predictions = predict(model, val_loader, device)
        val = compute_metrics(predictions["label"], predictions["p_malignant"], threshold)
        val["loss"] = predictions["loss"]

        row: dict = {"epoch": epoch}
        for name in HISTORY_METRICS:
            row["train_" + name] = train[name]
            row["val_" + name] = val[name]
        row["seconds"] = round(time.perf_counter() - start, 1)
        history.append(row)
        pd.DataFrame(history).to_csv(os.path.join(folder, "history.csv"), index=False)

        is_best = stopper.update(val["macro_f1"], epoch)
        if is_best:
            save_checkpoint(os.path.join(folder, "best.pt"), model, epoch, val["macro_f1"])
        print(f"epoch {epoch:2d} | loss {train['loss']:.4f} / {val['loss']:.4f} | "
              f"macro F1 {train['macro_f1']:.4f} / {val['macro_f1']:.4f} (train / val) | "
              f"{row['seconds']:.0f} s{' | saved' if is_best else ''}", flush=True)
        save_progress(progress_path, model, optimizer, scaler, stopper, history, train_loader, settings)

    return pd.DataFrame(history)
