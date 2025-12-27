# ML Model Comparison Platform (Streamlit + MLflow)

## What this is
Interactive benchmarking UI for classification models with:
- Proper preprocessing pipelines (scaling when needed)
- Cross-validation + metrics
- Plotly interactive visualizations (PCA + confusion matrix)
- MLflow tracking (runs, params, metrics, model artifacts)
- Optional Model Registry support
- Guardrails to prevent in-app training from melting laptops
- Background training job (UI stays responsive)

## Architecture
Streamlit is a control-plane UI:

[ Streamlit UI ]
      |
      v
[ ML Service Layer (models/evaluation/validation) ]
      |
      v
[ Training + Evaluation ]
      |
      v
[ MLflow Tracking + Artifacts (+ optional Registry) ]

## Scalability considerations
This app trains in-memory with scikit-learn:
- Suitable for small/medium tabular datasets.
- For large datasets:
  - Offload training to batch compute (Databricks/Spark/SageMaker)
  - Store artifacts in MLflow or object storage
  - Streamlit should only orchestrate runs and visualize results
- For concurrent users:
  - Run training asynchronously via job queues (Celery/RQ/Databricks Jobs)
  - Use Streamlit as frontend only

## Run locally
### Option A: Local venv
pip install -r requirements.txt
streamlit run app/main.py

### Option B: Docker Compose (MLflow + Streamlit)
docker compose up --build
- Streamlit: http://localhost:8501
- MLflow: http://localhost:5000
