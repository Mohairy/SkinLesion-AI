import os

import pandas as pd
import pytest
import torch
from torch import nn

from src.training import trainer
from src.training.trainer import EarlyStopping, fit, load_checkpoint, predict, save_checkpoint

CPU = torch.device("cpu")
CONFIG = {"training": {"max_epochs": 15, "patience": 3}, "evaluation": {"threshold": 0.5}}


def make_batches():
    """Easy fake data: malignant images are brighter."""
    torch.manual_seed(0)
    batches = []
    for i in range(4):
        labels = torch.tensor([0, 1] * 4)
        images = torch.rand(8, 3, 8, 8) * 0.2 + labels[:, None, None, None] * 0.8
        batches.append({"image": images, "label": labels, "image_id": [f"{i}_{j}" for j in range(8)]})
    return batches


def make_model():
    torch.manual_seed(0)
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2))


def test_early_stopping_waits_for_patience_and_ignores_equal_scores():
    stopper = EarlyStopping(patience=3)
    answers = []
    for epoch, score in enumerate([0.5, 0.7, 0.7, 0.6, 0.65], start=1):
        answers.append(stopper.update(score, epoch))
    assert answers == [True, True, False, False, False]
    assert stopper.should_stop and stopper.best_epoch == 2


def test_early_stopping_starts_counting_again_after_an_improvement():
    stopper = EarlyStopping(patience=2)
    for epoch, score in enumerate([0.5, 0.4, 0.6, 0.5], start=1):
        stopper.update(score, epoch)
    assert not stopper.should_stop


def test_checkpoint_gives_the_same_model_back(tmp_path):
    model = make_model()
    path = str(tmp_path / "best.pt")
    save_checkpoint(path, model, epoch=4, score=0.9)
    other = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 2))
    assert load_checkpoint(path, other) == {"epoch": 4, "val_macro_f1": 0.9}
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), other.parameters()))
    assert os.listdir(tmp_path) == ["best.pt"]


def test_fit_learns_and_saves(tmp_path):
    model, batches = make_model(), make_batches()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    history = fit(model, batches, batches, optimizer, CONFIG, str(tmp_path), CPU)
    assert history["val_macro_f1"].max() > 0.9
    assert len(pd.read_csv(tmp_path / "history.csv")) == len(history)
    best = load_checkpoint(str(tmp_path / "best.pt"), model)
    assert best["val_macro_f1"] == history["val_macro_f1"].max()
    assert len(predict(model, batches, CPU)["image_id"]) == 32


def test_fit_stops_early_and_keeps_the_best_epoch(tmp_path, monkeypatch):
    scores = iter([0.6, 0.8, 0.7, 0.7, 0.7, 0.99])
    real = trainer.compute_metrics
    calls = {"n": 0}

    def fake_metrics(*arguments):
        metrics = real(*arguments)
        calls["n"] += 1
        if calls["n"] % 2 == 0:  # every second call is the validation score
            metrics["macro_f1"] = next(scores)
        return metrics

    monkeypatch.setattr(trainer, "compute_metrics", fake_metrics)
    model, batches = make_model(), make_batches()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    history = fit(model, batches, batches, optimizer, CONFIG, str(tmp_path), CPU)
    assert len(history) == 5
    assert load_checkpoint(str(tmp_path / "best.pt"), model)["epoch"] == 2


class FakeData(torch.utils.data.Dataset):
    """Random noise is added to every image, like data augmentation."""

    def __len__(self):
        return 32

    def __getitem__(self, i):
        return {"image": torch.rand(3, 8, 8) + (i % 2) * 0.1, "label": i % 2, "image_id": str(i)}


def test_a_crashed_run_continues_and_gives_exactly_the_same_result(tmp_path):
    config = {"training": {"max_epochs": 5, "patience": 5}, "evaluation": {"threshold": 0.5}}

    def run(folder, crash_in_epoch=None):
        torch.manual_seed(1)
        model = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(3 * 8 * 8, 2))
        if crash_in_epoch:
            calls = {"n": 0}

            def crash(module, inputs):
                calls["n"] += module.training
                if calls["n"] > (crash_in_epoch - 1) * 4 + 2:  # in the middle of the epoch
                    raise RuntimeError("crash")

            model.register_forward_pre_hook(crash)
        loader = torch.utils.data.DataLoader(FakeData(), batch_size=8, shuffle=True,
                                             generator=torch.Generator().manual_seed(1))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        return model, fit(model, loader, make_batches(), optimizer, config, str(folder), CPU)

    model, history = run(tmp_path / "normal")
    with pytest.raises(RuntimeError, match="crash"):
        run(tmp_path / "crashed", crash_in_epoch=3)
    torch.manual_seed(99)
    resumed_model, resumed_history = run(tmp_path / "crashed")

    assert len(resumed_history) == 5
    assert history.drop(columns="seconds").equals(resumed_history.drop(columns="seconds"))
    assert all(torch.equal(a, b) for a, b in zip(model.parameters(), resumed_model.parameters()))


def test_progress_of_other_settings_is_refused(tmp_path):
    model, batches = make_model(), make_batches()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    fit(model, batches, batches, optimizer, CONFIG, str(tmp_path), CPU)
    other = {"training": {"max_epochs": 9, "patience": 3}, "evaluation": {"threshold": 0.5}}
    with pytest.raises(RuntimeError, match="other settings"):
        fit(model, batches, batches, optimizer, other, str(tmp_path), CPU)
