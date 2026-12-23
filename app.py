from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
import shap
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

st.set_page_config(page_title="Customer Churn & Retention Intelligence", page_icon="📉", layout="wide")

FEATURES = ["tenure_months", "monthly_charge", "support_tickets", "autopay", "usage_drop_pct", "contract_type_Month-to-Month", "contract_type_One-Year", "contract_type_Two-Year"]

@st.cache_data
def generate_dataset(n_rows: int = 4500, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 61, n_rows)
    charge = np.round(rng.uniform(25, 160, n_rows), 2)
    tickets = rng.poisson(1.4, n_rows)
    contract = rng.choice(["Month-to-Month", "One-Year", "Two-Year"], n_rows, p=[.55, .25, .20])
    autopay = rng.choice([0, 1], n_rows, p=[.35, .65])
    usage_drop = np.clip(rng.normal(12, 18, n_rows), -40, 85)
    contract_risk = np.select([contract == "Month-to-Month", contract == "One-Year"], [1.15, .2], default=-.5)
    logit = (-1.6 + contract_risk - .035 * tenure + .014 * charge + .32 * tickets - .45 * autopay + .025 * usage_drop)
    probability = 1 / (1 + np.exp(-logit))
    churn = rng.binomial(1, np.clip(probability, .02, .92))
    return pd.DataFrame({"customer_id": [f"CUST_{10000+i}" for i in range(n_rows)], "tenure_months": tenure, "monthly_charge": charge, "support_tickets": tickets, "contract_type": contract, "autopay": autopay, "usage_drop_pct": np.round(usage_drop, 1), "churned": churn})

def make_features(df: pd.DataFrame) -> pd.DataFrame:
    x = pd.get_dummies(df[["tenure_months", "monthly_charge", "support_tickets", "contract_type", "autopay", "usage_drop_pct"]], columns=["contract_type"], dtype=float)
    return x.reindex(columns=FEATURES, fill_value=0).astype(float)

@st.cache_resource
def train_pipeline(data_fingerprint: str, _df: pd.DataFrame):
    x = make_features(_df)
    y = _df["churned"].astype(int)
    x_fit, x_hold, y_fit, y_hold = train_test_split(x, y, test_size=.40, random_state=42, stratify=y)
    x_cal, x_test, y_cal, y_test = train_test_split(x_hold, y_hold, test_size=.50, random_state=43, stratify=y_hold)
    pos_weight = (y_fit == 0).sum() / max((y_fit == 1).sum(), 1)
    model = XGBClassifier(n_estimators=180, max_depth=4, learning_rate=.05, subsample=.85, colsample_bytree=.85, reg_lambda=1.0, scale_pos_weight=pos_weight, eval_metric="logloss", random_state=42, n_jobs=2)
    model.fit(x_fit, y_fit)
    calibrated = CalibratedClassifierCV(model, method="isotonic", cv="prefit")
    calibrated.fit(x_cal, y_cal)
    probabilities = calibrated.predict_proba(x_test)[:, 1]
    shap_values = shap.TreeExplainer(model).shap_values(x_test)
    metrics = {"roc_auc": roc_auc_score(y_test, probabilities), "pr_auc": average_precision_score(y_test, probabilities), "brier": brier_score_loss(y_test, probabilities), "churn_rate": float(y_test.mean())}
    return x_test, y_test, probabilities, model, calibrated, np.asarray(shap_values), metrics

st.title("Customer Churn & Retention Intelligence Engine")
st.caption("XGBoost · probability calibration · SHAP explainability · retention economics")
st.info("Portfolio demo using reproducible synthetic customer data. Do not interpret its simulated ROI or scores as real customer outcomes.")

with st.sidebar:
    st.header("Decision controls")
    threshold = st.slider("Churn probability threshold", .10, .90, .45, .05)
    offer_cost = st.number_input("Retention offer cost ($ / customer)", 1, 500, 25)
    save_rate = st.slider("Assumed save rate for targeted customers", .05, .80, .25, .05)
    st.divider()
    st.caption("The app trains on synthetic data at first load; cached results are reused during the session.")

df = generate_dataset()
fingerprint = f"{len(df)}-{int(df.churned.sum())}"
x_test, y_test, probs, model, calibrated, shap_values, metrics = train_pipeline(fingerprint, df)
preds = (probs >= threshold).astype(int)

m1, m2, m3, m4 = st.columns(4)
m1.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
m2.metric("PR-AUC", f"{metrics['pr_auc']:.3f}")
m3.metric("Brier score", f"{metrics['brier']:.3f}", help="Lower is better.")
m4.metric("F1 at selected threshold", f"{f1_score(y_test, preds, zero_division=0):.3f}")

tab_roi, tab_shap, tab_score, tab_data = st.tabs(["Retention economics", "Churn drivers (SHAP)", "Score a customer", "Sample data"])

with tab_roi:
    eval_df = x_test.copy()
    eval_df["actual_churn"] = y_test.to_numpy()
    eval_df["churn_probability"] = probs
    eval_df["targeted"] = preds
    eval_df["monthly_charge"] = x_test["monthly_charge"].to_numpy()
    eval_df["estimated_net_value"] = np.where(preds == 1, eval_df["monthly_charge"] * save_rate * 6 - offer_cost, 0.0)
    a, b, c = st.columns(3)
    a.metric("Precision", f"{precision_score(y_test, preds, zero_division=0):.1%}")
    b.metric("Recall", f"{recall_score(y_test, preds, zero_division=0):.1%}")
    c.metric("Customers targeted", f"{int(preds.sum()):,}")
    st.metric("Illustrative 6-month net retention value", f"${eval_df['estimated_net_value'].sum():,.0f}")
    st.caption("Illustration = monthly charge × assumed save rate × 6 months − offer cost, for targeted customers. It is not a causal estimate.")
    fig = px.histogram(eval_df, x="churn_probability", color="actual_churn", nbins=30, barmode="overlay", opacity=.70, title="Test-set calibrated churn probability distribution", labels={"actual_churn": "Observed churn"})
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(eval_df[["actual_churn", "churn_probability", "targeted", "estimated_net_value"]].head(25), use_container_width=True, hide_index=True)

with tab_shap:
    importance = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(shap_values).mean(axis=0)}).sort_values("mean_abs_shap")
    fig = px.bar(importance.tail(10), x="mean_abs_shap", y="feature", orientation="h", title="Top features by mean absolute SHAP value", labels={"mean_abs_shap": "Mean |SHAP|"})
    st.plotly_chart(fig, use_container_width=True)
    st.caption("SHAP values explain the underlying XGBoost model output. They describe associations learned from synthetic data, not causation.")

with tab_score:
    st.subheader("What-if customer scoring")
    c1, c2, c3 = st.columns(3)
    tenure = c1.slider("Tenure (months)", 1, 60, 8)
    charge = c2.slider("Monthly charge ($)", 25.0, 160.0, 95.0)
    tickets = c3.slider("Support tickets", 0, 10, 3)
    c4, c5, c6 = st.columns(3)
    drop = c4.slider("Usage drop (%)", -40.0, 85.0, 35.0)
    contract = c5.selectbox("Contract", ["Month-to-Month", "One-Year", "Two-Year"])
    autopay = c6.selectbox("Autopay enabled", [1, 0], format_func=lambda v: "Yes" if v else "No")
    one = pd.DataFrame([{"tenure_months": tenure, "monthly_charge": charge, "support_tickets": tickets, "contract_type": contract, "autopay": autopay, "usage_drop_pct": drop}])
    score = float(calibrated.predict_proba(make_features(one))[:, 1][0])
    st.metric("Predicted churn probability", f"{score:.1%}")
    st.progress(min(max(score, 0.0), 1.0))
    st.write("**Suggested action:** " + ("Prioritize proactive retention outreach." if score >= threshold else "Monitor; no immediate offer under the current threshold."))

with tab_data:
    st.dataframe(df.head(100), use_container_width=True, hide_index=True)
    st.download_button("Download synthetic customer data", df.to_csv(index=False).encode("utf-8"), "synthetic_customer_churn.csv", "text/csv")
