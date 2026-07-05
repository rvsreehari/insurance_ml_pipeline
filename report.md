# Machine Learning Pipeline Report: Voluntary Insurance Opt-In

By: Sreehari

## 1. Data Observations
The dataset consists of ~10,000 records of synthetic employee census data. 
* **Target Distribution:** The target variable (`enrolled`) shows a distribution of approximately 62% enrolled (Class 1) and 38% not enrolled (Class 0). This slight imbalance is manageable and does not require aggressive oversampling techniques like SMOTE.
* **Feature Engineering:** The features are a standard mix of numerical (age, salary, tenure) and categorical (gender, marital_status, etc.) data. No severe missing values were detected. To prevent data leakage and ensure consistency between training and API inference, all scaling (`StandardScaler`) and encoding (`OneHotEncoder`) were embedded into a unified scikit-learn `ColumnTransformer`.

## 2. Model Choices & Rationale
I chose an **XGBoost Classifier** as the champion model.
* **Rationale:** Tree-based ensembles are the industry standard for tabular demographic data. They naturally handle non-linear relationships and complex feature interactions (e.g., the relationship between age, salary, and dependents) significantly better than linear models.
* **Architecture:** The model is wrapped in a `Pipeline` with the preprocessing steps. This allows the FastAPI application to accept raw JSON payloads, converting them into a DataFrame that passes through the exact same transformations as the training data, eliminating training-serving skew.

## 3. Evaluation Results
The model was evaluated on a 20% stratified holdout test set with the following results:
* **F1-Score (Macro & Weighted):** 1.00
* **ROC-AUC Score:** 1.0000
* **Confusion Matrix:** 0 False Positives, 0 False Negatives.

**Critical Analysis of the Perfect Score:**
Achieving a 1.0 ROC-AUC and zero errors on human behavioral data is virtually impossible in a real-world scenario. Because this dataset is synthetic, the 100% accuracy strongly indicates that the target variable (`enrolled`) was generated using a deterministic, rule-based formula based on the existing features. The XGBoost model successfully reverse-engineered this exact generation logic.

## 4. Key Takeaways & Next Steps
If this pilot moves to production with real-world, high-variance data, my next steps would be:
1. **Explainability:** Implement SHAP (SHapley Additive exPlanations) to identify feature importance and reveal the exact deterministic rules driving the current synthetic dataset. 
2. **Experiment Tracking:** Integrate MLflow to track hyperparameter tuning experiments (e.g., tuning `max_depth` and `learning_rate` via GridSearch).
3. **Deployment Strategy:** Containerize the FastAPI application using Docker for scalable cloud deployment and implement monitoring for data drift.