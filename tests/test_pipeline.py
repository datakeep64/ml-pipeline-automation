import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import load_and_split, vectorize, MAX_FEATURES, LABEL_NAMES


# ── Unit tests ────────────────────────────────────────────────────────────────

def test_load_and_split_sizes():
    texts_train, texts_test, y_train, y_test, label_names = load_and_split()
    assert len(texts_train) > 1000
    assert len(texts_test) > 500
    assert len(texts_train) == len(y_train)
    assert len(texts_test) == len(y_test)


def test_load_and_split_label_names():
    *_, label_names = load_and_split()
    assert label_names == LABEL_NAMES
    assert len(label_names) == 4


def test_four_classes_present():
    _, _, y_train, y_test, _ = load_and_split()
    assert len(np.unique(y_train)) == 4
    assert len(np.unique(y_test)) == 4


def test_stratified_class_balance():
    _, _, y_train, y_test, _ = load_and_split()
    train_ratios = np.bincount(y_train) / len(y_train)
    test_ratios = np.bincount(y_test) / len(y_test)
    for tr, te in zip(train_ratios, test_ratios):
        assert abs(tr - te) < 0.10


def test_vectorize_feature_count():
    texts_train, texts_test, *_ = load_and_split()
    X_train, X_test, vec = vectorize(texts_train, texts_test)
    assert X_train.shape[1] == MAX_FEATURES
    assert X_test.shape[1] == MAX_FEATURES


def test_vectorize_shapes():
    texts_train, texts_test, y_train, y_test, _ = load_and_split()
    X_train, X_test, _ = vectorize(texts_train, texts_test)
    assert X_train.shape[0] == len(texts_train)
    assert X_test.shape[0] == len(texts_test)


def test_vectorize_non_negative():
    texts_train, texts_test, *_ = load_and_split()
    X_train, X_test, _ = vectorize(texts_train, texts_test)
    assert np.all(X_train >= 0)
    assert np.all(X_test >= 0)


def test_vectorize_no_nan():
    texts_train, texts_test, *_ = load_and_split()
    X_train, X_test, _ = vectorize(texts_train, texts_test)
    assert not np.any(np.isnan(X_train))
    assert not np.any(np.isnan(X_test))


# ── Integration test ──────────────────────────────────────────────────────────

def test_full_pipeline(tmp_path, monkeypatch):
    """End-to-end: preprocess → multi-model selection → evaluate with permutation importance."""
    monkeypatch.chdir(tmp_path)

    from src.preprocess import run as preprocess
    from src.train import train
    from src.evaluate import evaluate

    preprocess()

    assert (tmp_path / "data" / "X_train.npy").exists()
    assert (tmp_path / "model" / "vectorizer.pkl").exists()
    assert (tmp_path / "model" / "label_names.json").exists()
    assert (tmp_path / "model" / "feature_names.json").exists()

    model = train()

    assert (tmp_path / "model" / "model.pkl").exists()
    params_path = tmp_path / "model" / "params.json"
    assert params_path.exists()

    import json
    params = json.loads(params_path.read_text())
    assert "model" in params, "params.json must record which model was selected"
    assert "model_comparison" in params, "params.json must have comparison across all candidates"
    assert len(params["model_comparison"]) == 3, "Expected comparison of 3 models"
    assert params["cv_auc_mean"] >= 0.90, "Selected model must have CV AUC-OVR >= 0.90"

    metrics = evaluate()

    assert metrics["auc"] >= 0.92
    assert metrics["f1"] > 0.85
    assert "confusion_matrix" in metrics
    assert "top_features" in metrics
    assert len(metrics["top_features"]) == 10
    assert "permutation_importance" in metrics, "metrics.json must include permutation importance"
    assert len(metrics["permutation_importance"]) == 10
    for item in metrics["permutation_importance"]:
        assert "feature" in item
        assert "importance_mean" in item
        assert "importance_std" in item
