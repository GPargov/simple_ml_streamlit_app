import streamlit as st
from sklearn import datasets


@st.cache_data(show_spinner=False)
def load_builtin_dataset(name: str):
    if name == "Iris":
        d = datasets.load_iris()
    elif name == "Breast Cancer":
        d = datasets.load_breast_cancer()
    elif name == "Wine Dataset":
        d = datasets.load_wine()
    else:
        raise ValueError(f"Unknown dataset: {name}")

    return d.data, d.target, d.feature_names
