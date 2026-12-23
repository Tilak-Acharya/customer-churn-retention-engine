# Customer Churn & Retention Intelligence Engine

An end-to-end Streamlit portfolio app demonstrating binary churn classification, probability calibration, explainability, and cost-aware retention decision support.

**Live demo:** Add the deployed Streamlit URL here after deployment.

## What it includes
- Reproducible synthetic telecom/SaaS customer dataset (no API key or external data required).
- XGBoost classifier with a separate calibration split and isotonic probability calibration.
- ROC-AUC, PR-AUC, Brier score, precision, recall, and F1.
- SHAP global feature attribution.
- Interactive threshold, retention-offer cost, and assumed save-rate simulator.
- Single-customer what-if scoring and CSV export.

## Run locally
Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows Git Bash:
source .venv/Scripts/activate
# macOS/Linux:
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

## Data and limitations
The app generates synthetic data with an intentionally constructed churn relationship. Metrics are for demonstrating a workflow only; they are not evidence of real-world model performance. The retention value calculation is a transparent scenario assumption, not an estimated causal treatment effect.

## Deploy
Deploy `app.py` from this repository using [Streamlit Community Cloud](https://share.streamlit.io/). Choose branch `main`. The app requires no secrets.
