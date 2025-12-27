from __future__ import annotations

import os
import mlflow
import mlflow.sklearn


def configure_mlflow():
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "")
    if tracking_uri:
        mlflow.set_tracking_uri(tracking_uri)

    experiment = os.getenv("MLFLOW_EXPERIMENT", "Streamlit_ML_Demo")
    mlflow.set_experiment(experiment)


def is_local_tracking() -> bool:
    # Local file-based tracking (default if MLFLOW_TRACKING_URI is unset)
    uri = os.getenv("MLFLOW_TRACKING_URI", "")
    return uri == "" or uri.startswith("file:")


def safe_start_run(run_name: str):
    configure_mlflow()
    return mlflow.start_run(run_name=run_name)


def log_params(params: dict):
    for k, v in params.items():
        mlflow.log_param(k, v)


def log_metrics(metrics: dict):
    for k, v in metrics.items():
        if v is None:
            continue
        mlflow.log_metric(k, float(v))


def log_model(model, model_name: str | None = None):
    """
    Always logs model artifacts.
    Only tries registry when using a server-backed tracking URI.
    """
    if model_name and not is_local_tracking():
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            registered_model_name=model_name,
        )
    else:
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
        )
