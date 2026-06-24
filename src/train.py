import os
import json
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score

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

    # Cross-validation before final fit — gives an unbiased estimate on training data
    cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1)
    print(f"5-fold CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    model.fit(X_train, y_train)

    joblib.dump(model, f"{MODEL_DIR}/model.pkl")

    training_meta = {
        **PARAMS,
        "cv_auc_mean": round(float(cv_scores.mean()), 4),
        "cv_auc_std": round(float(cv_scores.std()), 4),
        "cv_folds": 5,
    }
    with open(f"{MODEL_DIR}/params.json", "w") as f:
        json.dump(training_meta, f, indent=2)

    print(f"Trained: {model.__class__.__name__} | {PARAMS['n_estimators']} trees | saved to {MODEL_DIR}/model.pkl")
    return model


if __name__ == "__main__":
    train()
