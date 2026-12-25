
import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

st.set_page_config(page_title="Loan Eligibility Predictor")

model = joblib.load("loan_model (1).pkl")
features = joblib.load("features (1).pkl")

st.title("Loan Eligibility Predictor")
st.write("Enter applicant details to predict loan eligibility.")

st.subheader("Applicant Details")

income = st.number_input("Applicant Income", min_value=0, value=5000)
co_income = st.number_input("Coapplicant Income", min_value=0, value=0)
loan = st.number_input("Loan Amount", min_value=0, value=120)
term = st.number_input("Loan Amount Term", min_value=1, value=360)
credit = st.selectbox("Credit History", [1.0, 0.0])

if st.button("Predict Loan Eligibility"):

    applicant = pd.DataFrame([{
        "ApplicantIncome": income,
        "CoapplicantIncome": co_income,
        "LoanAmount": loan,
        "Loan_Amount_Term": term,
        "Credit_History": credit
    }])[features]

    prediction = model.predict(applicant)[0]
    probability = model.predict_proba(applicant)[0]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("Model Prediction: Approved")
    else:
        st.error("Model Prediction: Not Approved")

    st.write(f"Rejected Probability: {probability[0]*100:.2f}%")
    st.write(f"Approved Probability: {probability[1]*100:.2f}%")

    st.subheader("SHAP Explanation")

    lgbm = model.named_steps["classifier"]
    clean = model.named_steps["imputer"].transform(applicant)
    clean_df = pd.DataFrame(clean, columns=features)

    explainer = shap.TreeExplainer(lgbm)
    explanation = explainer(clean_df)

    if explanation.values.ndim == 3:
        explanation = explanation[:, :, 1]

    fig, ax = plt.subplots(figsize=(8, 5))
    shap.plots.waterfall(explanation[0], show=False)
    st.pyplot(fig)
    plt.close(fig)

st.info("Educational prototype only. This is not a real bank loan decision.")
