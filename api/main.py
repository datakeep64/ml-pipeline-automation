import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import json
import logging
from typing import Optional

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel
from src.predict import predict

MODEL_DIR = "model"

log = logging.getLogger(__name__)

app = FastAPI(
    title="ML Pipeline API",
    description=(
        "News topic classification pipeline — auto-selects the best model "
        "(RandomForest / LogisticRegression / SGDClassifier) by 5-fold CV macro-OVR AUC "
        "on the 20 Newsgroups dataset (Space / Sports / Politics / Technology)."
    ),
    version="3.0.0",
)


class PredictRequest(BaseModel):
    text: str


class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict


class FeatureImportance(BaseModel):
    rank: int
    feature: str
    importance_mean: float
    importance_std: float


class ExplainResponse(BaseModel):
    model: str
    cv_auc_mean: float
    model_comparison: dict
    feature_importances: list[FeatureImportance]


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest) -> PredictResponse:
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    try:
        return predict(req.text)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model not found. Run: python run_pipeline.py",
        )


@app.get("/explain", response_model=ExplainResponse)
def explain(
    feature_index: Optional[int] = Query(
        default=None,
        ge=0,
        le=1999,
        description="Return importance for a single TF-IDF feature (0–1999). Omit to return all top-10.",
    ),
) -> ExplainResponse:
    """Return model explanation: which model was selected, its CV AUC vs alternatives,
    and permutation-based feature importances ranked by impact on test accuracy.

    Optionally filter to a single feature by 0-based vocabulary index.
    """
    try:
        with open(f"{MODEL_DIR}/params.json") as f:
            params = json.load(f)
        with open(f"{MODEL_DIR}/metrics.json") as f:
            metrics = json.load(f)
    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Model artifacts not found. Run: python run_pipeline.py",
        ) from exc

    perm = metrics.get("permutation_importance", [])
    ranked = [
        FeatureImportance(
            rank=i + 1,
            feature=item["feature"],
            importance_mean=item["importance_mean"],
            importance_std=item["importance_std"],
        )
        for i, item in enumerate(perm)
    ]

    if feature_index is not None:
        try:
            with open(f"{MODEL_DIR}/feature_names.json") as f:
                feature_names = json.load(f)
        except FileNotFoundError as exc:
            raise HTTPException(
                status_code=503,
                detail="feature_names.json not found. Run: python run_pipeline.py",
            ) from exc

        if feature_index >= len(feature_names):
            raise HTTPException(status_code=422, detail="feature_index out of range")
        target_name = feature_names[feature_index]
        ranked = [r for r in ranked if r.feature == target_name]
        if not ranked:
            raise HTTPException(
                status_code=404,
                detail=f"Feature '{target_name}' not in top-10 permutation importances",
            )

    return ExplainResponse(
        model=params.get("model", "unknown"),
        cv_auc_mean=params.get("cv_auc_mean", 0.0),
        model_comparison=params.get("model_comparison", {}),
        feature_importances=ranked,
    )
