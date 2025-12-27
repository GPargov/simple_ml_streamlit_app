from __future__ import annotations

import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA


def pca_scatter(X, y, title: str):
    pca = PCA(n_components=2, random_state=42)
    X2 = pca.fit_transform(X)
    fig = px.scatter(
        x=X2[:, 0],
        y=X2[:, 1],
        color=y.astype(str),
        labels={"x": "PC1", "y": "PC2", "color": "Class"},
        title=title,
    )
    fig.update_layout(height=520)
    return fig


def confusion_matrix_heatmap(cm: np.ndarray, class_labels: list[str] | None = None):
    if class_labels is None:
        class_labels = [str(i) for i in range(cm.shape[0])]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=class_labels,
            y=class_labels,
            hovertemplate="Pred=%{x}<br>True=%{y}<br>Count=%{z}<extra></extra>",
        )
    )
    fig.update_layout(
        title="Confusion Matrix",
        xaxis_title="Predicted",
        yaxis_title="True",
        height=520,
    )
    return fig
