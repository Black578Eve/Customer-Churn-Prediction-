# 📉 Customer Churn Prediction

A Streamlit app that predicts if a customer will leave (churn) or stay, using XGBoost.

## Problem
Businesses lose money when customers leave. This app uses customer behaviour to predict churn risk early, so the business can act before the customer leaves.

## Data
50 sample customers with 4 features:
- **Tenure**: How many months the customer has stayed (1-72)
- **Monthly**: Monthly charges (25-120)
- **Tickets**: Support tickets raised (0-5)
- **Usage**: Usage hours (1-10)

Target: **Churn** (1 = Leave, 0 = Stay)

## Model
- Algorithm: XGBoost Classifier
- Train/Test split: 80% train, 20% test
- Metrics: Accuracy, Precision, Recall, F1 Score

## Results
- Accuracy: [fill from your app]
- Precision: [fill from your app]
- Recall: [fill from your app]
- F1 Score: [fill from your app]
