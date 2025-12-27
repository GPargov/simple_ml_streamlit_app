from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score


def evaluate(model, X_train, X_test, y_train, y_test) -> dict:
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    out: dict = {}
    out["accuracy"] = float(accuracy_score(y_test, preds))
    out["report_df"] = pd.DataFrame(classification_report(y_test, preds, output_dict=True)).T
    out["confusion_matrix"] = confusion_matrix(y_test, preds)

    # Optional AUC (binary or OVR multiclass when proba exists)
    auc = None
    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(X_test)
        try:
            if proba.shape[1] == 2:
                auc = float(roc_auc_score(y_test, proba[:, 1]))
            else:
                auc = float(roc_auc_score(y_test, proba, multi_class="ovr"))
        except Exception:
            auc = None
    out["auc"] = auc
    return out


def cross_validate(model, X, y, cv: int = 5) -> dict:
    splitter = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    scores = cross_val_score(model, X, y, cv=splitter, scoring="accuracy")
    return {"cv_mean": float(np.mean(scores)), "cv_std": float(np.std(scores))}
