import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline

def load_data(filepath: str) -> pd.DataFrame:
    """Loads the dataset and performs basic initial cleaning."""
    df = pd.read_csv(filepath)
    # Drop employee_id as it has no predictive power
    if 'employee_id' in df.columns:
        df = df.drop(columns=['employee_id'])
    return df

def get_preprocessor() -> ColumnTransformer:
    """
    Builds a scikit-learn ColumnTransformer to handle numerical 
    and categorical features separately.
    """
    numeric_features = ['age', 'salary', 'tenure_years']
    categorical_features = ['gender', 'marital_status', 'employment_type', 'region', 'has_dependents']

    # Standardize numerical features
    numeric_transformer = Pipeline(steps=[
        ('scaler', StandardScaler())
    ])

    # One-hot encode categorical features
    categorical_transformer = Pipeline(steps=[
        ('onehot', OneHotEncoder(handle_unknown='ignore', drop='first'))
    ])

    # Combine them into a single preprocessor
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numeric_transformer, numeric_features),
            ('cat', categorical_transformer, categorical_features)
        ])
    
    return preprocessor