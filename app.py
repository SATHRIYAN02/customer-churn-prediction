import streamlit as st
import pandas as pd
import joblib

model = joblib.load("models/churn_model.pkl")

st.title("Customer Churn Prediction System")

gender = st.selectbox("Gender", ["Female", "Male"])
senior = st.selectbox("Senior Citizen", [0, 1])
partner = st.selectbox("Partner", ["No", "Yes"])
dependents = st.selectbox("Dependents", ["No", "Yes"])
tenure = st.slider("Tenure", 0, 72, 12)
phoneservice = st.selectbox("Phone Service", ["No", "Yes"])
multiplelines = st.selectbox("Multiple Lines", ["No", "Yes"])
internetservice = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
onlinesecurity = st.selectbox("Online Security", ["No", "Yes"])
onlinebackup = st.selectbox("Online Backup", ["No", "Yes"])
deviceprotection = st.selectbox("Device Protection", ["No", "Yes"])
techsupport = st.selectbox("Tech Support", ["No", "Yes"])
streamingtv = st.selectbox("Streaming TV", ["No", "Yes"])
streamingmovies = st.selectbox("Streaming Movies", ["No", "Yes"])
contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
paperlessbilling = st.selectbox("Paperless Billing", ["No", "Yes"])
paymentmethod = st.selectbox(
    "Payment Method",
    ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"]
)
monthlycharges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)
totalcharges = st.number_input("Total Charges", 0.0, 10000.0, 1000.0)

if st.button("Predict"):
    charge_ratio = totalcharges / (tenure + 1)

    if tenure <= 12:
        tenure_group = "0-12"
    elif tenure <= 24:
        tenure_group = "13-24"
    elif tenure <= 48:
        tenure_group = "25-48"
    else:
        tenure_group = "49-72"

    total_services = sum([
        1 if phoneservice == "Yes" else 0,
        1 if multiplelines == "Yes" else 0,
        1 if onlinesecurity == "Yes" else 0,
        1 if onlinebackup == "Yes" else 0,
        1 if deviceprotection == "Yes" else 0,
        1 if techsupport == "Yes" else 0,
        1 if streamingtv == "Yes" else 0,
        1 if streamingmovies == "Yes" else 0
    ])

    input_df = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phoneservice,
        "MultipleLines": multiplelines,
        "InternetService": internetservice,
        "OnlineSecurity": onlinesecurity,
        "OnlineBackup": onlinebackup,
        "DeviceProtection": deviceprotection,
        "TechSupport": techsupport,
        "StreamingTV": streamingtv,
        "StreamingMovies": streamingmovies,
        "Contract": contract,
        "PaperlessBilling": paperlessbilling,
        "PaymentMethod": paymentmethod,
        "MonthlyCharges": monthlycharges,
        "TotalCharges": totalcharges,
        "TenureGroup": tenure_group,
        "ChargeRatio": charge_ratio,
        "TotalServices": total_services
    }])

    prob = model.predict_proba(input_df)[0][1]
    pred = model.predict(input_df)[0]

    if prob < 0.35:
        risk = "Low"
    elif prob < 0.70:
        risk = "Medium"
    else:
        risk = "High"

    st.subheader("Prediction Result")
    st.write("Churn Prediction:", "Yes" if pred == 1 else "No")
    st.write("Churn Probability:", round(prob * 100, 2), "%")
    st.write("Risk Level:", risk)

    if risk == "High":
        st.warning("Suggested Action: Offer discount, annual contract, and customer support package.")
    elif risk == "Medium":
        st.info("Suggested Action: Send retention offers and service engagement messages.")
    else:
        st.success("Suggested Action: Maintain regular customer engagement.")