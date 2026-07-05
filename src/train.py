import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
from xgboost import XGBClassifier
from sklearn.pipeline import Pipeline

from preprocessing import load_data, get_preprocessor

def main():
    # 1. Load Data
    print("Loading data...")
    df = load_data('../data/employee_data.csv')
    
    X = df.drop(columns=['enrolled'])
    y = df['enrolled']
    
    # 2. Split Data (Stratified ensures the 0/1 ratio is maintained)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    # 3. Build the full pipeline (Preprocessing + Model)
    print("Building model pipeline...")
    model_pipeline = Pipeline(steps=[
        ('preprocessor', get_preprocessor()),
        ('classifier', XGBClassifier(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=5,
            scale_pos_weight=1, # Adjust this if the classes are highly imbalanced
            random_state=42
        ))
    ])
    
    # 4. Train Model
    print("Training XGBoost model...")
    model_pipeline.fit(X_train, y_train)
    
    # 5. Evaluate Model
    print("Evaluating model...")
    y_pred = model_pipeline.predict(X_test)
    y_prob = model_pipeline.predict_proba(X_test)[:, 1]
    
    print("\n--- Classification Report ---")
    print(classification_report(y_test, y_pred))
    
    print("\n--- Confusion Matrix ---")
    print(confusion_matrix(y_test, y_pred))
    
    roc_auc = roc_auc_score(y_test, y_prob)
    print(f"\nROC-AUC Score: {roc_auc:.4f}")
    
    # 6. Save the pipeline
    os.makedirs('../models', exist_ok=True)
    model_path = '../models/insurance_model_pipeline.pkl'
    joblib.dump(model_pipeline, model_path)
    print(f"\nModel pipeline saved to {model_path}")

if __name__ == "__main__":
    main()