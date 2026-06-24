import json
import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    accuracy_score,
)

DATA_DIR = "data"
MODEL_DIR = "model"
AUC_THRESHOLD = 0.92


def evaluate() -> dict:
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    model = joblib.load(f"{MODEL_DIR}/model.pkl")

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    # Core metrics
    auc = round(float(roc_auc_score(y_test, y_prob)), 4)
    f1 = round(float(f1_score(y_test, y_pred)), 4)
    acc = round(float(accuracy_score(y_test, y_pred)), 4)

    # Confusion matrix — [[TN, FP], [FN, TP]]
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Feature importances (top 10) — useful for clinical interpretability
    feature_names = list(load_breast_cancer().feature_names)
    importances = model.feature_importances_
    top_features = [
        {"feature": feature_names[i], "importance": round(float(importances[i]), 4)}
        for i in np.argsort(importances)[::-1][:10]
    ]

    metrics = {
        "auc": auc,
        "f1": f1,
        "accuracy": acc,
        "confusion_matrix": cm,
        "top_features": top_features,
    }

    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"AUC: {auc} | F1: {f1} | Accuracy: {acc}")
    print(f"Confusion matrix (TN/FP/FN/TP): {cm}")
    print("\nTop 5 features by importance:")
    for feat in top_features[:5]:
        print(f"  {feat['feature']}: {feat['importance']}")
    print()
    print(classification_report(y_test, y_pred, target_names=["Malignant", "Benign"]))

    if auc < AUC_THRESHOLD:
        raise ValueError(f"AUC {auc} below threshold {AUC_THRESHOLD} — pipeline failed")

    print(f"Evaluation passed (AUC >= {AUC_THRESHOLD})")
    return metrics


if __name__ == "__main__":
    evaluate()
