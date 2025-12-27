from __future__ import annotations

import pandas as pd


class DatasetValidationError(ValueError):
    pass


def load_and_validate_csv(file, target_col: str) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    try:
        df = pd.read_csv(file)
    except Exception as e:
        raise DatasetValidationError(f"Failed to read CSV: {e}") from e

    if df.empty:
        raise DatasetValidationError("CSV is empty.")

    if target_col not in df.columns:
        raise DatasetValidationError(
            f"Target column '{target_col}' not found. Available columns: {list(df.columns)}"
        )

    y = df[target_col]
    X = df.drop(columns=[target_col])

    # Coerce all features to numeric
    for c in X.columns:
        X[c] = pd.to_numeric(X[c], errors="coerce")

    if X.isna().all(axis=None):
        raise DatasetValidationError("All feature values became NaN after numeric coercion.")

    # Basic missing handling: drop rows where target is missing; fill feature NaNs with column median
    mask = ~y.isna()
    X = X.loc[mask].copy()
    y = y.loc[mask].copy()

    if X.empty:
        raise DatasetValidationError("No rows left after removing missing target values.")

    X = X.fillna(X.median(numeric_only=True))

    # Ensure target is categorical-ish (classification)
    # If numeric continuous with many unique values, warn via caller (we won’t hard-fail).
    feature_names = list(X.columns)
    return X, y, feature_names
