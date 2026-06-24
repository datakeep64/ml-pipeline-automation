# ML Pipeline Automation System

A reproducible, production-style ML workflow for **news topic classification** — TF-IDF feature extraction, automated multi-model selection by 5-fold CV, evaluation with threshold gating, and a FastAPI inference endpoint — containerised with Docker and automated via GitHub Actions CI/CD.

![CI](https://github.com/datakeep64/ml-pipeline-automation/actions/workflows/pipeline.yml/badge.svg)

## Dataset

**20 Newsgroups** (sklearn built-in) — 4 topic categories: Space, Sports, Politics, Technology.
~2,100 train articles, ~1,400 test articles, 2,000 TF-IDF features. Headers/footers/quotes removed so the model learns from article body text, not metadata.

## Pipeline

```
git push → install deps → pytest → preprocess → train → evaluate (AUC gate) → docker build
```

Evaluation fails the CI run automatically if macro-OVR AUC drops below 0.92.

## Model selection

Three candidate models are compared by 5-fold CV macro-OVR AUC; the winner is auto-selected:

| Model | Rationale |
|-------|-----------|
| LogisticRegression | Strong linear baseline for TF-IDF |
| RandomForest | Non-linear ensemble; feature importance built-in |
| SGDClassifier | O(n) SGD — scales to millions of articles without full retraining |

Permutation importance is run post-selection to explain which TF-IDF terms drove accuracy.

## Run locally

```bash
git clone https://github.com/datakeep64/ml-pipeline-automation
cd ml-pipeline-automation
pip install -r requirements.txt

python src/preprocess.py   # fetch 20 Newsgroups, TF-IDF vectorise → data/ + model/vectorizer.pkl
python src/train.py        # 5-fold CV model selection → model/model.pkl
python src/evaluate.py     # metrics + AUC threshold gate → model/metrics.json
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
POST /predict  { "text": "article text to classify" }
GET  /explain  → top-10 permutation-important TF-IDF terms + model comparison
GET  /explain?feature_index=42  → importance for a specific vocabulary term
```

Example:
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "NASA launches new mission to study Jupiter moons using next-generation probes."}'
```

Response:
```json
{
  "prediction": "Space",
  "confidence": 0.9412,
  "probabilities": {"Space": 0.9412, "Sports": 0.0021, "Politics": 0.0115, "Technology": 0.0452}
}
```

## Project structure

```
ml-pipeline-automation/
├── src/
│   ├── preprocess.py   # 20 Newsgroups fetch, TF-IDF vectorise, save artifacts
│   ├── train.py        # 5-fold CV multi-model selection, save best model
│   ├── evaluate.py     # multi-class metrics + AUC gate + permutation importance
│   └── predict.py      # load vectorizer + model, classify text
├── api/
│   └── main.py         # FastAPI /predict + /explain endpoints
├── tests/
│   └── test_pipeline.py
├── Dockerfile
├── .github/workflows/pipeline.yml
└── requirements.txt
```

## Tests

```bash
pytest tests/ -v
```

9 tests: data loading, vectorization shapes/values, stratified class balance, end-to-end pipeline integration.

## Part of

[datakeep64.github.io](https://datakeep64.github.io) — Applied AI portfolio
