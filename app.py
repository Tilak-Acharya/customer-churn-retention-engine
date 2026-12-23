from __future__ import annotations

import io
import numpy as np
import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Customer Churn & Retention Intelligence | v2", page_icon="📉", layout="wide")
DATA_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]
CATEGORICAL = ["gender", "Partner", "Dependents", "PhoneService", "MultipleLines", "InternetService",
               "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
               "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]

@st.cache_data(ttl=86400, show_spinner="Loading IBM's public historical telco sample…")
def load_public_data() -> pd.DataFrame:
    response = requests.get(DATA_URL, timeout=45)
    response.raise_for_status()
    frame = pd.read_csv(io.BytesIO(response.content))
    frame["TotalCharges"] = pd.to_numeric(frame["TotalCharges"].replace(" ", np.nan), errors="coerce")
    return frame

@st.cache_data(show_spinner="Training and evaluating the churn model…")
def train_model(data: pd.DataFrame):
    x = data[NUMERIC + CATEGORICAL].copy()
    y = data["Churn"].map({"Yes": 1, "No": 0}).astype(int)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.25, random_state=42, stratify=y
    )
    prep = ColumnTransformer([
        ("numeric", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
        ("categorical", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                                  ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
    ])
    model = Pipeline([("prep", prep), ("classifier", LogisticRegression(max_iter=1500, class_weight="balanced"))])
    model.fit(x_train, y_train)
    probabilities = model.predict_proba(x_test)[:, 1]
    metrics = {"roc_auc": roc_auc_score(y_test, probabilities),
               "pr_auc": average_precision_score(y_test, probabilities),
               "base_rate": float(y_test.mean())}
    return model, x_test, y_test, probabilities, metrics

st.title("Customer Churn & Retention Intelligence")
st.caption("Version 2 · Real historical sample · Logistic regression · Holdout evaluation · Retention prioritization")
st.info("This version replaces simulated customers with IBM's public, fictional Telco Customer Churn sample. It is historical teaching data—not a live feed or a representation of any real telecom operator.")

with st.sidebar:
    st.header("Data & decision controls")
    uploaded = st.file_uploader("Use another compatible customer CSV", type=["csv"])
    threshold = st.slider("Churn-risk threshold", 0.10, 0.90, 0.40, 0.05)
    monthly_margin = st.number_input("Assumed monthly contribution ($)", min_value=0.0, value=35.0, step=5.0)
    save_rate = st.slider("Assumed save rate", 0.05, 0.80, 0.25, 0.05)
    offer_cost = st.number_input("Offer cost per targeted customer ($)", min_value=0.0, value=20.0, step=5.0)

try:
    data = pd.read_csv(uploaded) if uploaded is not None else load_public_data()
    if uploaded is not None:
        data["TotalCharges"] = pd.to_numeric(data.get("TotalCharges"), errors="coerce")
    required = set(NUMERIC + CATEGORICAL + ["Churn"])
    missing = sorted(required - set(data.columns))
    if missing:
        st.error("CSV is missing required IBM Telco fields: " + ", ".join(missing))
        st.stop()
    data = data.dropna(subset=["Churn"]).copy()
    data["Churn"] = data["Churn"].astype(str).str.strip()
    data = data[data["Churn"].isin(["Yes", "No"])]
    if len(data) < 100 or data["Churn"].nunique() < 2:
        st.error("Please provide at least 100 valid rows with both Churn=Yes and Churn=No.")
        st.stop()
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.markdown(f"Download the CSV directly from [IBM's public sample repository]({DATA_URL}) and upload it in the sidebar.")
    st.stop()

model, x_test, y_test, probs, metrics = train_model(data)
pred = (probs >= threshold).astype(int)
scored = x_test.copy().reset_index(drop=True)
scored["observed_churn"] = y_test.reset_index(drop=True)
scored["churn_probability"] = probs
scored["risk_band"] = pd.cut(probs, [-0.001, 0.30, 0.60, 1.001], labels=["Low", "Medium", "High"])
scored["target_for_review"] = pred
scored["illustrative_6m_net_value"] = np.where(pred == 1, monthly_margin * 6 * save_rate - offer_cost, 0.0)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Historical customers", f"{len(data):,}")
m2.metric("Observed churn rate", f"{(data['Churn'] == 'Yes').mean():.1%}")
m3.metric("Holdout ROC-AUC", f"{metrics['roc_auc']:.3f}")
m4.metric("Holdout PR-AUC", f"{metrics['pr_auc']:.3f}")
st.caption("Evaluation uses a stratified random 75/25 holdout because this sample does not contain a reliable customer observation timestamp for temporal backtesting.")

t1, t2, t3, t4 = st.tabs(["Executive overview", "Model evaluation", "Retention worklist", "Data & methodology"])
with t1:
    a, b = st.columns(2)
    with a:
        counts = data["Churn"].value_counts().rename_axis("Churn outcome").reset_index(name="Customers")
        st.plotly_chart(px.bar(counts, x="Churn outcome", y="Customers", color="Churn outcome", title="Historical churn outcome"), use_container_width=True)
    with b:
        contract = data.groupby(["Contract", "Churn"]).size().reset_index(name="Customers")
        contract["Share"] = contract["Customers"] / contract.groupby("Contract")["Customers"].transform("sum")
        st.plotly_chart(px.bar(contract, x="Contract", y="Share", color="Churn", barmode="stack", title="Churn mix by contract", labels={"Share": "Share of contract group"}), use_container_width=True)
    st.subheader("Customer profile signals")
    left, right = st.columns(2)
    with left:
        st.plotly_chart(px.box(data, x="Churn", y="tenure", color="Churn", title="Tenure distribution by churn outcome"), use_container_width=True)
    with right:
        st.plotly_chart(px.box(data, x="Churn", y="MonthlyCharges", color="Churn", title="Monthly charges by churn outcome"), use_container_width=True)
with t2:
    precision = precision_score(y_test, pred, zero_division=0)
    recall = recall_score(y_test, pred, zero_division=0)
    f1 = f1_score(y_test, pred, zero_division=0)
    a, b, c = st.columns(3)
    a.metric("Precision", f"{precision:.1%}")
    b.metric("Recall", f"{recall:.1%}")
    c.metric("F1 score", f"{f1:.3f}")
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    st.plotly_chart(px.imshow(cm, text_auto=True, x=["Predicted stay", "Predicted churn"], y=["Actual stay", "Actual churn"], color_continuous_scale="Blues", title="Holdout confusion matrix"), use_container_width=True)
    importance = pd.Series(np.abs(model.named_steps["classifier"].coef_[0]), index=model.named_steps["prep"].get_feature_names_out()).sort_values().tail(15).reset_index()
    importance.columns = ["Feature", "Absolute coefficient"]
    st.plotly_chart(px.bar(importance, x="Absolute coefficient", y="Feature", orientation="h", title="Largest standardized logistic-regression coefficients"), use_container_width=True)
    st.caption("Absolute coefficients show model association strength, not causality. Direction is intentionally omitted from this magnitude chart.")
with t3:
    eligible = scored[scored["target_for_review"] == 1].sort_values("churn_probability", ascending=False)
    a, b, c = st.columns(3)
    a.metric("Customers flagged", f"{len(eligible):,}")
    b.metric("Average risk among flagged", f"{eligible['churn_probability'].mean():.1%}" if len(eligible) else "—")
    c.metric("Illustrative net value", f"${eligible['illustrative_6m_net_value'].sum():,.0f}")
    st.caption("Illustration only: (monthly contribution × 6 × assumed save rate) − offer cost. It is not a causal uplift estimate or a forecast.")
    show_cols = ["tenure", "Contract", "MonthlyCharges", "InternetService", "PaymentMethod", "churn_probability", "risk_band", "illustrative_6m_net_value"]
    st.dataframe(eligible[show_cols].head(100).style.format({"MonthlyCharges": "${:,.2f}", "churn_probability": "{:.1%}", "illustrative_6m_net_value": "${:,.2f}"}), use_container_width=True, hide_index=True)
    st.download_button("Download scored retention worklist", eligible[show_cols].to_csv(index=False).encode(), "churn_retention_worklist.csv", "text/csv")
with t4:
    st.markdown(f"""
    **Dataset:** IBM Telco Customer Churn sample, a fictional telecom provider's customer snapshot. The commonly distributed sample contains 7,043 records and 21 source columns. [Source CSV]({DATA_URL}) · [IBM source repository](https://github.com/IBM/telco-customer-churn-on-icp4d).

    **Refresh behavior:** the app downloads the public CSV and caches it for 24 hours. Use the upload control to test another compatible snapshot. This is not a streaming API and the historical sample is not continuously updated.

    **Method:** stratified random 75/25 train/test split; median/mode imputation; standard scaling and one-hot encoding; class-weighted logistic regression; ROC-AUC, PR-AUC, precision, recall, F1 and confusion matrix.

    **Limitations:** no reliable observation timestamp for time-based validation; no intervention outcomes; no causal uplift model; no live customer records. Scores should be treated as a reproducible portfolio demonstration, not operational targeting advice.
    """)
    st.download_button("Download the loaded dataset", data.to_csv(index=False).encode(), "ibm_telco_churn_historical.csv", "text/csv")
