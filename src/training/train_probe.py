"""Train the small E2 layer on saved image features."""
import copy

import torch
import torch.nn as nn
from sklearn.metrics import f1_score


def get_probabilities(head, features):
    """Probability of malignant (0 to 1) for each image."""
    head.eval()
    with torch.no_grad():
        scores = head(features)
    return torch.softmax(scores, dim=1)[:, 1]


def train_probe(head, train_x, train_y, val_x, val_y, settings, threshold):
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=settings["head_lr"], weight_decay=settings["weight_decay"]
    )
    loss_function = nn.CrossEntropyLoss()
    batch_size = settings["batch_size"]

    history = []
    best_f1 = -1
    best_weights = None
    epochs_without_improvement = 0

    for epoch in range(1, settings["max_epochs"] + 1):
        # 1. Learn from the training images, in a new random order each epoch
        head.train()
        order = torch.randperm(len(train_x)).to(train_x.device)
        total_loss = 0
        for start in range(0, len(train_x), batch_size):
            batch = order[start:start + batch_size]
            loss = loss_function(head(train_x[batch]), train_y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch)

        # 2. Check on the validation images
        probabilities = get_probabilities(head, val_x)
        predictions = (probabilities >= threshold).int()
        val_f1 = f1_score(val_y.cpu(), predictions.cpu(), average="macro")
        train_loss = total_loss / len(train_x)
        history.append({"epoch": epoch, "train_loss": train_loss, "val_macro_f1": val_f1})
        print(f"epoch {epoch}: train loss {train_loss:.4f}, val macro F1 {val_f1:.4f}")

        # 3. Keep the best version; stop early when it no longer improves
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_weights = copy.deepcopy(head.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement == settings["patience"]:
                break

    head.load_state_dict(best_weights)
    return history
