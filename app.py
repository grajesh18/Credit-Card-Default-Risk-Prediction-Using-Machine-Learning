import pandas as pd
import joblib

# Load the trained model
model = joblib.load("credit_default_model.pkl")

# Sample customer data
customer = {
    "LIMIT_BAL": 50000,
    "SEX": 2,
    "EDUCATION": 2,
    "MARRIAGE": 1,
    "AGE": 35,
    "PAY_0": 0,
    "PAY_2": 0,
    "PAY_3": 0,
    "PAY_4": 0,
    "PAY_5": 0,
    "PAY_6": 0,
    "BILL_AMT1": 25000,
    "BILL_AMT2": 22000,
    "BILL_AMT3": 20000,
    "BILL_AMT4": 18000,
    "BILL_AMT5": 16000,
    "BILL_AMT6": 15000,
    "PAY_AMT1": 3000,
    "PAY_AMT2": 3000,
    "PAY_AMT3": 2500,
    "PAY_AMT4": 2500,
    "PAY_AMT5": 2000,
    "PAY_AMT6": 2000
}

# Convert dictionary to DataFrame
customer_df = pd.DataFrame([customer])

# Make prediction
prediction = model.predict(customer_df)

# Display result
print("Prediction Result")
print("-----------------")

if prediction[0] == 0:
    print("Customer is NOT likely to default on the next payment.")
else:
    print("Customer is likely to default on the next payment.")