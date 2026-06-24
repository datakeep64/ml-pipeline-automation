import os
import json
import logging
import numpy as np
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import cross_val_score

DATA_DIR = "data"
MODEL_DIR = "model"

log = logging.getLogger(__name__)

# Three candidate models suited to high-dimensional TF-IDF text features.
# SGDClassifier replaces kernel-SVM: equivalent linear discriminant but
# O(n) training — important when the corpus grows to millions of articles.
_CANDIDATES = {
    "RandomForest": RandomForestClassifier(
        n_estimators=100, max_depth=10, random_state=42, n_jobs=-1
    ),
    "LogisticRegression": LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "SGDClassifier": SGDClassifier(
        loss="log_loss", max_iter=1000, random_state=42, n_jobs=-1
    ),
}


def _select_best(X_train: np.ndarray, y_train: np.ndarray) -> tuple[str, object, dict]:
    """Run 5-fold CV AUC for each candidate and return (name, model, comparison_dict)."""
    results = {}
    for name, model in _CANDIDATES.items():
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="roc_auc_ovr", n_jobs=-1)
        results[name] = {"mean": round(float(scores.mean()), 4), "std": round(float(scores.std()), 4)}
        log.info("%-22s CV AUC-OVR: %.4f ± %.4f", name, scores.mean(), scores.std())

    best_name = max(results, key=lambda k: results[k]["mean"])
    log.info("Best model: %s (AUC %.4f)", best_name, results[best_name]["mean"])
    return best_name, _CANDIDATES[best_name], results


def train() -> object:
    os.makedirs(MODEL_DIR, exist_ok=True)

    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    y_train = np.load(f"{DATA_DIR}/y_train.npy")

    best_name, best_model, comparison = _select_best(X_train, y_train)

    best_model.fit(X_train, y_train)
    joblib.dump(best_model, f"{MODEL_DIR}/model.pkl")

    params_out = {
        "model": best_name,
        "cv_folds": 5,
        "cv_auc_mean": comparison[best_name]["mean"],
        "cv_auc_std": comparison[best_name]["std"],
        "model_comparison": comparison,
    }
    with open(f"{MODEL_DIR}/params.json", "w") as f:
        json.dump(params_out, f, indent=2)

    log.info("Saved %s → %s/model.pkl", best_name, MODEL_DIR)
    return best_model


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s  %(message)s")
    train()
