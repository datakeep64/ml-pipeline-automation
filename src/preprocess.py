import os
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_DIR = "data"
MODEL_DIR = "model"


def load_and_split(test_size: float = 0.2, random_state: int = 42):
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return X_train, X_test, y_train, y_test, data.feature_names


def scale(X_train: np.ndarray, X_test: np.ndarray):
    scaler = StandardScaler()
    return scaler.fit_transform(X_train), scaler.transform(X_test), scaler


def run() -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test, _ = load_and_split()
    X_train_s, X_test_s, scaler = scale(X_train, X_test)

    np.save(f"{DATA_DIR}/X_train.npy", X_train_s)
    np.save(f"{DATA_DIR}/X_test.npy", X_test_s)
    np.save(f"{DATA_DIR}/y_train.npy", y_train)
    np.save(f"{DATA_DIR}/y_test.npy", y_test)
    joblib.dump(scaler, f"{MODEL_DIR}/scaler.pkl")

    print(f"Preprocessed: {X_train_s.shape[0]} train, {X_test_s.shape[0]} test samples | {X_train_s.shape[1]} features")


if __name__ == "__main__":
    run()
