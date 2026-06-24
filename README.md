# ML Pipeline Automation System

A reproducible, production-style ML workflow — data preprocessing, model training, evaluation with threshold gating, and a FastAPI inference endpoint — containerised with Docker and automated via GitHub Actions CI/CD.

![CI](https://github.com/datakeep64/ml-pipeline-automation/actions/workflows/pipeline.yml/badge.svg)

## Pipeline

```
git push → install deps → pytest → preprocess → train → evaluate (AUC gate) → docker build
```

Evaluation fails the CI run automatically if AUC drops below 0.92.

## Run locally

```bash
git clone https://github.com/datakeep64/ml-pipeline-automation
cd ml-pipeline-automation
pip install -r requirements.txt

python src/preprocess.py   # split + scale → data/
python src/train.py        # train RandomForest → model/
python src/evaluate.py     # metrics + threshold check
uvicorn api.main:app --reload  # start API on :8000
```

## Docker

```bash
docker build -t ml-pipeline .
docker run -p 8000:8000 ml-pipeline
```

## API

```
GET  /health
POST /predict  { "features": [30 floats] }
```

Example:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": [17.99, 10.38, 122.8, 1001.0, 0.1184, 0.2776, 0.3001, 0.1471, 0.2419, 0.07871, 1.095, 0.9053, 8.589, 153.4, 0.006399, 0.04904, 0.05373, 0.01587, 0.03003, 0.006193, 25.38, 17.33, 184.6, 2019.0, 0.1622, 0.6656, 0.7119, 0.2654, 0.4601, 0.1189]}'
```

## Dataset

Breast Cancer Wisconsin — 569 samples, 30 features, binary classification (malignant / benign).

## Project structure

```
ml-pipeline-automation/
├── src/
│   ├── preprocess.py   # load, split, scale, save artifacts
│   ├── train.py        # train RandomForest, save model
│   ├── evaluate.py     # metrics + AUC threshold gate
│   └── predict.py      # load model, run inference
├── api/
│   └── main.py         # FastAPI /predict endpoint
├── tests/
│   └── test_pipeline.py
├── Dockerfile
├── .github/workflows/pipeline.yml
└── requirements.txt
```

## Part of

[datakeep64.github.io](https://datakeep64.github.io) — Applied AI portfolio
