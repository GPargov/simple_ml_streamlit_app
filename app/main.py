from __future__ import annotations

import concurrent.futures as cf
import os

import pandas as pd
import streamlit as st
from sklearn.model_selection import train_test_split

from data import load_builtin_dataset
from validation import load_and_validate_csv, DatasetValidationError
from models import build_model, default_params
from evaluation import evaluate, cross_validate
from visualization import pca_scatter, confusion_matrix_heatmap
from observability import enforce_size_guardrails
from mlflow_utils import safe_start_run, log_params, log_metrics, log_model, is_local_tracking

st.set_page_config(page_title="ML Model Comparison Platform", layout="wide")
st.title("ML Model Comparison Platform")
st.caption("Interactive benchmarking • MLflow tracking • Guardrails • Plotly visuals")

@st.cache_resource
def executor():
    return cf.ThreadPoolExecutor(max_workers=1)

if "future" not in st.session_state:
    st.session_state.future = None
if "result" not in st.session_state:
    st.session_state.result = None

# ---------------- Sidebar: data source ----------------
st.sidebar.header("Data Source")
source = st.sidebar.radio("Choose data", ["Built-in", "Upload CSV"], index=0)

X = y = feature_names = None
dataset_label = None

if source == "Built-in":
    dataset_name = st.sidebar.selectbox("Dataset", ["Iris", "Breast Cancer", "Wine Dataset"])
    X, y, feature_names = load_builtin_dataset(dataset_name)
    dataset_label = dataset_name
else:
    uploaded = st.sidebar.file_uploader("CSV file", type=["csv"])
    target_col = st.sidebar.text_input("Target column", value="target")
    if uploaded is None:
        st.info("Upload a CSV to continue.")
        st.stop()
    try:
        X_df, y_ser, feature_names = load_and_validate_csv(uploaded, target_col=target_col)
        X, y = X_df.values, y_ser.values
        dataset_label = f"CSV({uploaded.name})"
    except DatasetValidationError as e:
        st.error(str(e))
        st.stop()

# ---------------- Guardrails ----------------
enforce_size_guardrails(
    n_rows=X.shape[0],
    n_cols=X.shape[1],
    max_cells=int(os.getenv("MAX_CELLS", "5000000")),
)

# ---------------- Sidebar: model ----------------
st.sidebar.header("Model")
classifier_name = st.sidebar.selectbox("Classifier", ["KNN", "SVM", "Random Forest"])

params = default_params(classifier_name)
if classifier_name == "KNN":
    params["K"] = st.sidebar.slider("K", 1, 50, int(params["K"]), key="knn_k")
elif classifier_name == "SVM":
    params["C"] = st.sidebar.slider("C", 0.01, 50.0, float(params["C"]), key="svm_c")
else:
    params["max_depth"] = st.sidebar.slider("max_depth", 2, 30, int(params["max_depth"]), key="rf_depth")
    params["n_estimators"] = st.sidebar.slider("n_estimators", 50, 600, int(params["n_estimators"]), key="rf_estimators")

st.sidebar.header("Run")
test_size = st.sidebar.slider("Test size", 0.1, 0.5, 0.2, 0.05)
cv_folds = st.sidebar.slider("CV folds", 3, 10, 5, 1)
register_model = st.sidebar.checkbox("Register model (server MLflow only)", value=False)

run_btn = st.sidebar.button("Train & Evaluate", type="primary")

def train_job():
    model = build_model(classifier_name, params)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=float(test_size),
        random_state=42,
        stratify=y if len(set(y)) > 1 else None,
    )

    run_name = f"{classifier_name} | {dataset_label}"

    with safe_start_run(run_name):
        log_params({"dataset": dataset_label, "model": classifier_name, **params, "test_size": test_size, "cv": cv_folds})

        eval_out = evaluate(model, X_train, X_test, y_train, y_test)
        cv_out = cross_validate(model, X, y, cv=cv_folds)

        log_metrics({"accuracy": eval_out["accuracy"], "auc": eval_out["auc"], "cv_mean": cv_out["cv_mean"], "cv_std": cv_out["cv_std"]})

        model_name = f"Streamlit_{classifier_name}".replace(" ", "_") if register_model else None
        log_model(model, model_name=model_name)

        return {"ok": True, "eval": eval_out, "cv": cv_out}
    # If something raises inside MLflow, it will bubble up; Streamlit will show the exception.

# ---------------- Run trigger ----------------
if run_btn:
    st.session_state.result = None

    # Key fix: local MLflow (file/sqlite) => run synchronously (reliable)
    if is_local_tracking():
        with st.spinner("Training (local mode)..."):
            st.session_state.result = train_job()
    else:
        # server-backed MLflow => background is safe
        st.session_state.future = executor().submit(train_job)

# ---------------- Background completion handling ----------------
future = st.session_state.future
if future is not None:
    if future.done():
        st.session_state.result = future.result()
        st.session_state.future = None
        st.rerun()
    else:
        st.warning("Training in background… (UI remains responsive)")
        st.stop()

# ---------------- UI ----------------
tab_overview, tab_eval, tab_viz, tab_export = st.tabs(["Overview", "Evaluation", "Visualizations", "Export"])

with tab_overview:
    c1, c2, c3 = st.columns(3)
    c1.metric("Rows", f"{X.shape[0]:,}")
    c2.metric("Columns", f"{X.shape[1]:,}")
    c3.metric("Classes", f"{len(set(y)):,}")
    st.write("Feature names (first 20):", (feature_names or [])[:20])

with tab_eval:
    if not st.session_state.result:
        st.info("Click **Train & Evaluate** to run.")
        st.stop()

    result = st.session_state.result
    if not result.get("ok"):
        st.error("Run failed.")
        st.stop()

    eval_out = result["eval"]
    cv_out = result["cv"]

    c1, c2, c3 = st.columns(3)
    c1.metric("Accuracy", f"{eval_out['accuracy']:.3f}")
    c2.metric("CV Mean", f"{cv_out['cv_mean']:.3f}")
    c3.metric("CV Std", f"{cv_out['cv_std']:.3f}")

    if eval_out["auc"] is not None:
        st.metric("AUC", f"{eval_out['auc']:.3f}")

    st.subheader("Classification report")
    st.dataframe(eval_out["report_df"], use_container_width=True)

    st.subheader("Confusion matrix")
    st.plotly_chart(confusion_matrix_heatmap(eval_out["confusion_matrix"]), use_container_width=True)

with tab_viz:
    st.subheader("Interactive PCA")
    st.plotly_chart(pca_scatter(X, pd.Series(y), title=f"PCA: {dataset_label}"), use_container_width=True)

with tab_export:
    if not st.session_state.result:
        st.info("Run a training first.")
        st.stop()

    eval_out = st.session_state.result["eval"]
    st.download_button(
        "Download classification report (CSV)",
        data=eval_out["report_df"].to_csv(index=True).encode("utf-8"),
        file_name="classification_report.csv",
        mime="text/csv",
    )
    st.download_button(
        "Download confusion matrix (CSV)",
        data=pd.DataFrame(eval_out["confusion_matrix"]).to_csv(index=False).encode("utf-8"),
        file_name="confusion_matrix.csv",
        mime="text/csv",
    )
