import numpy as np
import joblib
from sklearn.datasets import load_breast_cancer

MODEL_DIR = "model"


def predict(features: list[float]) -> dict:
    scaler = joblib.load(f"{MODEL_DIR}/scaler.pkl")
    model = joblib.load(f"{MODEL_DIR}/model.pkl")

    X = np.array(features, dtype=float).reshape(1, -1)
    X_scaled = scaler.transform(X)

    pred = int(model.predict(X_scaled)[0])
    prob = model.predict_proba(X_scaled)[0]
    label = load_breast_cancer().target_names[pred]

    return {
        "prediction": label,
        "confidence": round(float(prob[pred]), 4),
        "probabilities": {
            "malignant": round(float(prob[0]), 4),
            "benign": round(float(prob[1]), 4),
        },
    }


if __name__ == "__main__":
    sample = list(load_breast_cancer().data[0])
    print(predict(sample))
