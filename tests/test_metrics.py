import pytest

from src.evaluation.metrics import (
    compute_metrics,
    load_predictions,
    save_confusion_matrix,
    save_predictions,
)


def test_compute_metrics_perfect():
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5)

    assert m["number_of_images"] == 4
    assert m["macro_f1"] == 1.0
    assert m["accuracy"] == 1.0
    assert m["balanced_accuracy"] == 1.0
    assert m["malignant_recall"] == 1.0
    assert m["specificity"] == 1.0
    assert m["roc_auc"] == 1.0
    assert (m["true_benign"], m["false_alarm"], m["missed_cancer"], m["caught_cancer"]) == (2, 0, 0, 2)


def test_compute_metrics_with_errors():
    m = compute_metrics([0, 0, 1, 1], [0.2, 0.7, 0.4, 0.9], threshold=0.5)

    assert m["accuracy"] == pytest.approx(0.5)
    assert m["malignant_recall"] == pytest.approx(0.5)
    assert m["specificity"] == pytest.approx(0.5)
    assert (m["true_benign"], m["false_alarm"], m["missed_cancer"], m["caught_cancer"]) == (1, 1, 1, 1)


def test_save_and_load_predictions(tmp_path):
    out = tmp_path / "predictions_val.csv"
    save_predictions(out, ["img1", "img2"], [0, 1], [0.2, 0.8])
    df = load_predictions(out)

    assert list(df.columns) == ["image_id", "label", "p_malignant", "prediction"]
    assert df["prediction"].tolist() == [0, 1]


def test_load_predictions_rejects_missing_columns(tmp_path):
    bad = tmp_path / "bad.csv"
    bad.write_text("image_id,label\nimg1,0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_predictions(bad)


def test_save_confusion_matrix(tmp_path):
    m = compute_metrics([0, 0, 1, 1], [0.1, 0.6, 0.4, 0.9])
    img = tmp_path / "cm.png"
    save_confusion_matrix(m, str(img), title="test")
    assert img.exists() and img.stat().st_size > 0
