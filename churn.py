import streamlit as st
import pandas as pd
import plotly.express as px
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

st.title("🏦 Customer Churn Prediction")

# 1. DATA
data = {
    'Tenure':  [2, 60, 3, 48, 1, 36, 4, 72, 5, 24,
                2, 54, 6, 42, 3, 66, 7, 30, 1, 58,
                8, 44, 2, 62, 9, 38, 4, 50, 6, 28,
                3, 68, 10, 46, 2, 56, 5, 34, 7, 64,
                1, 40, 8, 52, 4, 70, 6, 32, 3, 60],

    'Monthly': [110, 30, 100, 40, 120, 35, 95, 25, 105, 50,
                115, 32, 90, 45, 108, 28, 85, 55, 118, 33,
                80, 42, 112, 30, 75, 48, 98, 38, 88, 52,
                102, 27, 70, 44, 116, 36, 92, 50, 84, 29,
                120, 46, 78, 39, 96, 26, 86, 54, 104, 31],

    'Tickets': [5, 0, 4, 1, 5, 0, 4, 0, 5, 2,
                5, 0, 3, 1, 4, 0, 3, 2, 5, 0,
                3, 1, 5, 0, 2, 1, 4, 0, 3, 2,
                4, 0, 2, 1, 5, 0, 4, 2, 3, 0,
                5, 1, 2, 0, 4, 0, 3, 2, 5, 0],

    'Usage':   [1, 9, 2, 8, 1, 7, 2, 10, 1, 6,
                1, 8, 3, 7, 2, 9, 3, 5, 1, 8,
                3, 7, 1, 9, 4, 6, 2, 8, 3, 5,
                2, 10, 4, 7, 1, 8, 2, 6, 3, 9,
                1, 6, 4, 8, 2, 10, 3, 5, 1, 9],

    'Churn':   [1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                1, 0, 1, 0, 1, 0, 1, 0, 1, 0,
                1, 0, 1, 0, 0, 0, 1, 0, 1, 0,
                1, 0, 0, 0, 1, 0, 1, 0, 1, 0,
                1, 0, 0, 0, 1, 0, 1, 0, 1, 0]
}

df = pd.DataFrame(data)
with st.expander("Churn Data"): st.dataframe(df)
st.dataframe(df.head())

# 2. TRAIN
X = df[['Tenure', 'Monthly', 'Tickets', 'Usage']]
y = df['Churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = XGBClassifier(eval_metric='logloss')
model.fit(X_train, y_train)

pred = model.predict(X_test)
st.write("Accuracy:", round(accuracy_score(y_test, pred), 2))
st.write("Precision:", round(precision_score(y_test, pred), 2))
st.write("Recall:", round(recall_score(y_test, pred), 2))
st.write("F1 Score:", round(f1_score(y_test, pred), 2))
st.divider()

# 3. INPUT
st.subheader(" 🏧 Try Your Own Customer")
tenure = st.slider("Tenure (months)", 1, 72, 12)
monthly = st.slider("Monthly Charges", 25, 120, 70)
tickets = st.slider("Support Tickets", 0, 5, 1)
usage = st.slider("Usage Hours", 1, 10, 5)
st.divider()

# 4. PREDICT + PROBABILITY + DONUT
if st.button("Predict"):
    proba = model.predict_proba([[tenure, monthly, tickets, usage]])[0][1]
    result = model.predict([[tenure, monthly, tickets, usage]])[0]

    st.info(f"Churn probability: {proba:.1%}")
    st.progress(float(proba))

    if result == 1:
        st.error("🚨 High Churn Risk")
    else:
        st.success("💡 Customer Will Stay")

    chart_data = pd.DataFrame({
        'Result': ['Churn', 'Stay'],
        'Probability': [proba, 1 - proba]
    })

    fig = px.pie(
        chart_data,
        names='Result',
        values='Probability',
        hole=0.6,
        title="Churn vs Stay Probability",
        color='Result',
        color_discrete_map={'Churn': 'red', 'Stay': 'green'}
    )
    st.plotly_chart(fig)

# 5. FEATURE IMPORTANCE
st.subheader("What Causes Churn Most?")

importance_data = pd.DataFrame({
    'Feature': X.columns,
    'Importance': model.feature_importances_
})

fig2 = px.bar(
    importance_data,
    x='Importance',
    y='Feature',
    orientation='h',
    title="Feature Importance"
)
st.plotly_chart(fig2)

st.caption("⚠️ Warning: Trained on 50 sample customers. Stay within Tenure 1-72, Monthly 25-120, Tickets 0-5, Usage 1-10. Outside these ranges is extrapolation. Learning project, not a real business tool.")