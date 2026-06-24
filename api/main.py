import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.predict import predict

app = FastAPI(
    title="ML Pipeline API",
    description="Breast cancer classification — RandomForest trained on Wisconsin dataset",
    version="1.0.0",
)


class PredictRequest(BaseModel):
    features: list[float]


class PredictResponse(BaseModel):
    prediction: str
    confidence: float
    probabilities: dict


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResponse)
def predict_endpoint(req: PredictRequest) -> PredictResponse:
    if len(req.features) != 30:
        raise HTTPException(
            status_code=422,
            detail=f"Expected 30 features, got {len(req.features)}",
        )
    try:
        return predict(req.features)
    except FileNotFoundError:
        raise HTTPException(
            status_code=503,
            detail="Model not found. Run: python src/preprocess.py && python src/train.py",
        )
