import streamlit as st
from src.predict import load_model, predict_customer

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="centered")
st.title("Customer Churn Predictor")
st.write("Enter customer details below to estimate churn risk.")

try:
    model = load_model()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

with st.form("churn_form"):
    col1, col2 = st.columns(2)
    with col1:
        tenure = st.slider("Tenure (months)", min_value=1, max_value=72, value=12)
        monthly_charges = st.number_input(
            "Monthly Charges ($)", min_value=10.0, max_value=200.0, value=65.0, step=1.0
        )
        total_charges = st.number_input(
            "Total Charges ($)", min_value=10.0, max_value=15000.0, value=float(tenure * 65), step=10.0
        )
        tickets = st.number_input(
            "Support Tickets (Last 3 Months)", min_value=0, max_value=20, value=1, step=1
        )
    with col2:
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        )
        paperless = st.selectbox("Paperless Billing", ["Yes", "No"])

    submitted = st.form_submit_button("Predict Churn")

if submitted:
    payload = {
        "tenure": tenure,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "support_tickets_3m": tickets,
        "Contract": contract,
        "InternetService": internet,
        "PaymentMethod": payment,
        "PaperlessBilling": paperless,
    }
    result = predict_customer(payload, model=model)
    prob_pct = result["churn_probability"] * 100

    st.metric("Churn Probability", f"{prob_pct:.1f}%")
    if result["churn_prediction"] == 1:
        st.warning(f"Prediction: **{result['churn_label']}**")
    else:
        st.success(f"Prediction: **{result['churn_label']}**")