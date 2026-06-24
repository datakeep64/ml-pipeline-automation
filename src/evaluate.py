import json
import numpy as np
import joblib
from sklearn.metrics import classification_report, roc_auc_score, f1_score, accuracy_score

DATA_DIR = "data"
MODEL_DIR = "model"
AUC_THRESHOLD = 0.92


def evaluate() -> dict:
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    model = joblib.load(f"{MODEL_DIR}/model.pkl")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        "auc": round(float(roc_auc_score(y_test, y_prob)), 4),
        "f1": round(float(f1_score(y_test, y_pred)), 4),
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
    }

    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"AUC: {metrics['auc']} | F1: {metrics['f1']} | Accuracy: {metrics['accuracy']}")
    print(classification_report(y_test, y_pred, target_names=["Malignant", "Benign"]))

    if metrics["auc"] < AUC_THRESHOLD:
        raise ValueError(f"AUC {metrics['auc']} below threshold {AUC_THRESHOLD} — pipeline failed")

    print(f"Evaluation passed (AUC >= {AUC_THRESHOLD})")
    return metrics


if __name__ == "__main__":
    evaluate()
