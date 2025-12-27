from __future__ import annotations

from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_model(name: str, params: dict):
    if name == "KNN":
        model = KNeighborsClassifier(n_neighbors=int(params["K"]))
        return Pipeline([("scaler", StandardScaler()), ("model", model)])

    if name == "SVM":
        model = SVC(C=float(params["C"]), probability=True)
        return Pipeline([("scaler", StandardScaler()), ("model", model)])

    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=int(params["n_estimators"]),
            max_depth=int(params["max_depth"]),
            random_state=42,
            n_jobs=-1,
        )

    raise ValueError(f"Unknown model: {name}")


def default_params(name: str) -> dict:
    if name == "KNN":
        return {"K": 5}
    if name == "SVM":
        return {"C": 1.0}
    if name == "Random Forest":
        return {"max_depth": 8, "n_estimators": 200}
    raise ValueError(f"Unknown model: {name}")
