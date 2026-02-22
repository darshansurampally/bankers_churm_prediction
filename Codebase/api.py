from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
import joblib
import os

# FastAPI App
app = FastAPI(title="Customer Churn Prediction API")

# Load Model + Feature List
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "churn_model.pkl")

artifact = joblib.load(MODEL_PATH)
model = artifact["model"]
feature_names = artifact["features"]

# Input Schema
class CustomerInput(BaseModel):
    Customer_Age: int
    Dependent_count: int
    Months_on_book: int
    Total_Relationship_Count: int
    Months_Inactive_12_mon: int
    Contacts_Count_12_mon: int
    Credit_Limit: float
    Total_Trans_Amt: float
    Total_Trans_Ct: int
    Avg_Utilization_Ratio: float
    High_Credit: int


# Prediction Endpoint
@app.post("/predict")
def predict_churn(data: CustomerInput):
    # Convert input to dict
    input_dict = data.dict()

    # Create full feature dataframe (fill missing with 0)
    input_df = pd.DataFrame([input_dict])
    input_df = input_df.reindex(columns=feature_names, fill_value=0)

    prediction = model.predict(input_df)[0]

    return {
        "churn_prediction": (
            "Attrited Customer" if prediction == 1 else "Existing Customer"
        )
    }

# Health Check
@app.get("/")
def health():
    return {"status": "API running"}
