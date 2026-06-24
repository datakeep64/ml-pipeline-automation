import json
import numpy as np
import joblib

MODEL_DIR = "model"


def predict(text: str) -> dict:
    vectorizer = joblib.load(f"{MODEL_DIR}/vectorizer.pkl")
    model = joblib.load(f"{MODEL_DIR}/model.pkl")

    with open(f"{MODEL_DIR}/label_names.json") as f:
        label_names = json.load(f)

    X = vectorizer.transform([text]).toarray()
    pred = int(model.predict(X)[0])
    prob = model.predict_proba(X)[0]

    return {
        "prediction": label_names[pred],
        "confidence": round(float(prob[pred]), 4),
        "probabilities": {label_names[i]: round(float(p), 4) for i, p in enumerate(prob)},
    }


if __name__ == "__main__":
    sample = (
        "NASA launches new mission to explore the outer planets of the solar system, "
        "with scientists hoping to gather data on Jupiter's moons."
    )
    print(predict(sample))
