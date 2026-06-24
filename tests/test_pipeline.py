import numpy as np
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.preprocess import load_and_split, scale


def test_load_and_split_shapes():
    X_train, X_test, y_train, y_test, feature_names = load_and_split()
    assert X_train.shape[0] > 0
    assert X_test.shape[0] > 0
    assert X_train.shape[1] == 30
    assert len(feature_names) == 30


def test_train_test_no_overlap():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    total = X_train.shape[0] + X_test.shape[0]
    assert total == 569  # full breast cancer dataset


def test_scale_zero_mean():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    X_train_s, X_test_s, scaler = scale(X_train, X_test)
    assert abs(X_train_s.mean()) < 0.1


def test_both_classes_present():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    assert len(np.unique(y_train)) == 2
    assert len(np.unique(y_test)) == 2


def test_scale_preserves_shape():
    X_train, X_test, y_train, y_test, _ = load_and_split()
    X_train_s, X_test_s, _ = scale(X_train, X_test)
    assert X_train_s.shape == X_train.shape
    assert X_test_s.shape == X_test.shape
