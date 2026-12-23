# Customer Churn & Retention Intelligence — v2

A Streamlit portfolio app using IBM's public, fictional Telco Customer Churn sample. It replaces the original synthetic-only demo with a reproducible historical-data workflow.

## Features
- Downloads and caches the IBM sample CSV for 24 hours; also supports a compatible CSV upload.
- Cleans numeric `TotalCharges`, imputes missing values, scales numeric features and one-hot encodes categorical features.
- Trains class-weighted logistic regression with a stratified 75/25 holdout.
- Reports ROC-AUC, PR-AUC, precision, recall, F1 and a confusion matrix.
- Explores churn patterns and exports a threshold-based retention worklist.
- Includes explicit assumptions and limitations for illustrative retention economics.

## Run
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Data provenance
IBM Telco Customer Churn sample: https://github.com/IBM/telco-customer-churn-on-icp4d
CSV: https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv

This is a fictional, historical snapshot—not a live feed. No actual telecom customer records are used. The sample has no reliable event timestamp for time-based backtesting. Retention value is a scenario calculation, not a causal estimate.
