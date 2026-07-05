from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import pandas as pd
import joblib
import os

app = FastAPI(title="Insurance Opt-in Prediction API")

# 1. Load the model at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), '../models/insurance_model_pipeline.pkl')
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    model = None
    print("Warning: Model file not found. Run train.py first.")

# 2. Define the input schema using Pydantic
class EmployeeData(BaseModel):
    age: int
    gender: str
    marital_status: str
    salary: float
    employment_type: str
    region: str
    has_dependents: str
    tenure_years: float

# 3. Health Check Endpoint
@app.get("/")
def home():
    return {"message": "Insurance Prediction API is running. Send a POST request to /predict."}

# 4. Prediction Endpoint
@app.post("/predict")
def predict_opt_in(data: EmployeeData):
    if model is None:
        raise HTTPException(status_code=500, detail="Model not loaded. Train the model first.")
    
    # Convert input payload to DataFrame
    # Using data.model_dump() converts the Pydantic model to a dictionary
    input_df = pd.DataFrame([data.model_dump()])
    
    try:
        # Get probability and class prediction
        raw_probability = model.predict_proba(input_df)[0][1]
        raw_prediction = model.predict(input_df)[0]
        
        # CRITICAL FIX: Cast NumPy outputs to native Python types so FastAPI can JSON serialize them
        probability = float(raw_probability)
        prediction = int(raw_prediction)
        
        return {
            "enrolled_prediction": prediction,
            "enrollment_probability": round(probability, 4)
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))