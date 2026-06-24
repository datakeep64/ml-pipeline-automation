import json
import logging
import numpy as np
import joblib
from sklearn.inspection import permutation_importance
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

log = logging.getLogger(__name__)


def evaluate() -> dict:
    X_test = np.load(f"{DATA_DIR}/X_test.npy")
    y_test = np.load(f"{DATA_DIR}/y_test.npy")
    X_train = np.load(f"{DATA_DIR}/X_train.npy")
    model = joblib.load(f"{MODEL_DIR}/model.pkl")

    with open(f"{MODEL_DIR}/label_names.json") as f:
        label_names = json.load(f)
    with open(f"{MODEL_DIR}/feature_names.json") as f:
        feature_names = json.load(f)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)

    auc = round(float(roc_auc_score(y_test, y_prob, multi_class="ovr", average="macro")), 4)
    f1 = round(float(f1_score(y_test, y_pred, average="macro")), 4)
    acc = round(float(accuracy_score(y_test, y_pred)), 4)
    cm = confusion_matrix(y_test, y_pred).tolist()

    # Built-in importance (tree-based only; absent for LR / SVM)
    builtin_features = []
    if hasattr(model, "feature_importances_"):
        imp = model.feature_importances_
        builtin_features = [
            {"feature": feature_names[i], "importance": round(float(imp[i]), 4)}
            for i in np.argsort(imp)[::-1][:10]
        ]

    # Permutation importance — works for any estimator; more reliable than built-in
    perm = permutation_importance(
        model, X_test, y_test, n_repeats=10, random_state=42, n_jobs=-1,
        scoring="accuracy",
    )
    perm_features = [
        {
            "feature": feature_names[i],
            "importance_mean": round(float(perm.importances_mean[i]), 4),
            "importance_std": round(float(perm.importances_std[i]), 4),
        }
        for i in np.argsort(perm.importances_mean)[::-1][:10]
    ]

    metrics = {
        "auc": auc,
        "f1": f1,
        "accuracy": acc,
        "confusion_matrix": cm,
        "top_features": builtin_features if builtin_features else perm_features,
        "permutation_importance": perm_features,
    }

    with open(f"{MODEL_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    log.info("AUC (macro-OVR): %s | F1 (macro): %s | Accuracy: %s", auc, f1, acc)
    log.info("Confusion matrix:\n%s", np.array(cm))
    log.info(
        "\n%s",
        classification_report(y_test, y_pred, target_names=label_names),
    )
    log.info("Top 5 features by permutation importance:")
    for feat in perm_features[:5]:
        log.info("  %-25s %.4f ± %.4f", feat["feature"], feat["importance_mean"], feat["importance_std"])

    if auc < AUC_THRESHOLD:
        raise ValueError(f"AUC {auc} below threshold {AUC_THRESHOLD} — pipeline failed")

    log.info("Evaluation passed (AUC >= %s)", AUC_THRESHOLD)
    return metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(name)s  %(message)s")
    evaluate()
