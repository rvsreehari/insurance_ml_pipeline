
```markdown
# Insurance Opt-In Prediction Pipeline

This repository contains an end-to-end machine learning pipeline that processes synthetic census-style employee data and predicts the likelihood of enrollment in a voluntary insurance product.

## Project Structure
* `src/preprocessing.py`: Contains scikit-learn transformers for robust feature engineering.
* `src/train.py`: Model training script using XGBoost.
* `api/api.py`: A FastAPI application serving the trained model for real-time predictions.
* `models/`: Directory where the trained pipeline artifact is saved.

## Prerequisites
* **Python 3.11+ (64-bit is required** to run the modern XGBoost and Pandas dependencies).

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone <your-github-repo-link>
   cd insurance_ml_pipeline

```

2. **Install dependencies:**
```bash
pip install -r requirements.txt

```


3. **Data Placement:**
Ensure the `employee_data.csv` file is placed inside a `data/` folder at the root directory.

## Running the Pipeline

**Step 1: Train the Model**
This script processes the data, trains the XGBoost classifier, outputs evaluation metrics, and saves the serialized model pipeline.

```bash
cd src
python train.py

```

**Step 2: Start the Prediction API**
The API uses FastAPI and Uvicorn to serve predictions.

```bash
cd ../api
uvicorn api:app --reload

```

**Step 3: Test the API**
Once the server is running, navigate to `http://127.0.0.1:8000/docs` in your browser to use the interactive Swagger UI, or test it via cURL:

```bash
curl -X POST "[http://127.0.0.1:8000/predict](http://127.0.0.1:8000/predict)" \
     -H "Content-Type: application/json" \
     -d '{"age": 35, "gender": "Male", "marital_status": "Married", "salary": 82000.0, "employment_type": "Full-time", "region": "South", "has_dependents": "Yes", "tenure_years": 4.5}'

```

```

```