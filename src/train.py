import os
import json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier

DATA_DIR = "data"
MODEL_DIR = "model"

PARAMS = {
    "n_estimators": 100,
    "max_depth": 10,
    "random_state": 42,
    "n_jobs": -1,
}


def train() -> RandomForestClassifier:
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")

    model = RandomForestClassifier(**PARAMS)
    model.fit(X_train, y_train)

    joblib.dump(model, f"{MODEL_DIR}/model.pkl")
    with open(f"{MODEL_DIR}/params.json", "w") as f:
        json.dump(PARAMS, f, indent=2)

    print(f"Trained: {model.__class__.__name__} | {PARAMS['n_estimators']} trees | saved to {MODEL_DIR}/model.pkl")
    return model


if __name__ == "__main__":
    train()
