import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import load_and_split, scale


# ── Unit tests ────────────────────────────────────────────────────────────────

def test_load_and_split_shapes():
    X_train, X_test, y_train, y_test, feature_names = load_and_split()
    assert X_train.shape[0] > 0
    assert X_test.shape[0] > 0
    assert X_train.shape[1] == 30
    assert len(feature_names) == 30


def test_full_dataset_size():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    assert X_train.shape[0] + X_test.shape[0] == 569


def test_stratified_split_class_balance():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    train_ratio = np.mean(y_train)
    test_ratio = np.mean(y_test)
    assert abs(train_ratio - test_ratio) < 0.05


def test_scale_zero_mean():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    X_train_s, _, _ = scale(X_train, X_test)
    assert abs(X_train_s.mean()) < 0.1


def test_scale_unit_variance():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    X_train_s, _, _ = scale(X_train, X_test)
    assert abs(X_train_s.std() - 1.0) < 0.1


def test_scale_preserves_shape():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    X_train_s, X_test_s, _ = scale(X_train, X_test)
    assert X_train_s.shape == X_train.shape
    assert X_test_s.shape == X_test.shape


def test_no_nan_after_scaling():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    X_train_s, X_test_s, _ = scale(X_train, X_test)
    assert not np.any(np.isnan(X_train_s))
    assert not np.any(np.isnan(X_test_s))


def test_both_classes_present():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    assert len(np.unique(y_train)) == 2
    assert len(np.unique(y_test)) == 2


# ── Integration test ──────────────────────────────────────────────────────────

def test_full_pipeline(tmp_path, monkeypatch):
    """End-to-end: preprocess → multi-model selection → evaluate with permutation importance."""
    monkeypatch.chdir(tmp_path)

    from src.preprocess import run as preprocess
    from src.train import train
    from src.evaluate import evaluate

    preprocess()

    assert (tmp_path / "data" / "X_train.npy").exists()
    assert (tmp_path / "model" / "scaler.pkl").exists()

    model = train()

    assert (tmp_path / "model" / "model.pkl").exists()
    params_path = tmp_path / "model" / "params.json"
    assert params_path.exists()

    import json
    params = json.loads(params_path.read_text())
    assert "model" in params, "params.json must record which model was selected"
    assert "model_comparison" in params, "params.json must have comparison across all candidates"
    assert len(params["model_comparison"]) == 3, "Expected comparison of 3 models"
    assert params["cv_auc_mean"] >= 0.9, "Selected model must have CV AUC >= 0.90"

    metrics = evaluate()

    assert metrics["auc"] >= 0.92
    assert metrics["f1"] > 0.90
    assert "confusion_matrix" in metrics
    assert "top_features" in metrics
    assert len(metrics["top_features"]) == 10
    assert "permutation_importance" in metrics, "metrics.json must include permutation importance"
    assert len(metrics["permutation_importance"]) == 10
    for item in metrics["permutation_importance"]:
        assert "feature" in item
        assert "importance_mean" in item
        assert "importance_std" in item
