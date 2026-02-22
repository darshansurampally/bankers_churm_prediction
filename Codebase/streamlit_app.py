import streamlit as st
import pandas as pd
import requests

st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="centered"
)

st.title("💳 Credit Card Customer Churn Prediction")

DATA_PATH = "data/BankChurners.csv"
try:
    df = pd.read_csv(DATA_PATH)
    st.success("Dataset loaded successfully")
    st.write("Dataset Shape:", df.shape)
except Exception as e:
    st.error(f"Unable to load dataset: {e}")
    st.stop()

st.divider()
st.subheader("Enter Customer Details")

# User Inputs
Customer_Age = st.number_input("Customer Age", 18, 100, 45)
Dependent_count = st.number_input("Dependent Count", 0, 10, 2)
Months_on_book = st.number_input("Months on Book", 1, 100, 36)
Total_Relationship_Count = st.number_input("Total Relationship Count", 1, 10, 4)
Months_Inactive_12_mon = st.number_input("Inactive Months (Last 12 Months)", 0, 12, 3)
Contacts_Count_12_mon = st.number_input("Contacts Count (Last 12 Months)", 0, 12, 2)
Credit_Limit = st.number_input("Credit Limit", 1000.0, 50000.0, 5000.0)
Total_Trans_Amt = st.number_input("Total Transaction Amount", 0.0, 100000.0, 4000.0)
Total_Trans_Ct = st.number_input("Total Transaction Count", 0, 200, 60)
Avg_Utilization_Ratio = st.slider("Average Utilization Ratio", 0.0, 1.0, 0.35)

# Feature engineered input
High_Credit = 1 if Credit_Limit > df["Credit_Limit"].mean() else 0

# Prediction Button
if st.button("Predict Churn"):
    payload = {
        "Customer_Age": Customer_Age,
        "Dependent_count": Dependent_count,
        "Months_on_book": Months_on_book,
        "Total_Relationship_Count": Total_Relationship_Count,
        "Months_Inactive_12_mon": Months_Inactive_12_mon,
        "Contacts_Count_12_mon": Contacts_Count_12_mon,
        "Credit_Limit": Credit_Limit,
        "Total_Trans_Amt": Total_Trans_Amt,
        "Total_Trans_Ct": Total_Trans_Ct,
        "Avg_Utilization_Ratio": Avg_Utilization_Ratio,
        "High_Credit": High_Credit
    }

    try:
        response = requests.post(
            "http://127.0.0.1:8000/predict",
            json=payload,
            timeout=5
        )

        if response.status_code == 200:
            result = response.json()["churn_prediction"]
            st.success(f"Prediction Result: **{result}**")
        else:
            st.error("API returned an error")

    except requests.exceptions.ConnectionError:
        st.error("FastAPI server is not running")
    except Exception as e:
        st.error(f"Unexpected error: {e}")
