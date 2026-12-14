import pandas as pd 

def preprocess_data(df: pd.DataFrame, target_col:str = 'Churn') -> pd.DataFrame:
    df.columns = df.columns.str.strip()  # Strip whitespace from column names

    for col in ['customer_id', 'CustomerID', 'customerID']:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)


    if target_col in df.columns:
        target_values = set(df[target_col].dropna().astype(str).str.strip())
        if target_values <= {'Yes', 'No'}:
            df[target_col] = (
                df[target_col].astype(str).str.strip().map({'Yes': 1, 'No': 0})
            )

    if 'TotalCharges' in df.columns:
        df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors = 'coerce')

    if 'SeniorCitizen' in df.columns:
        df['SeniorCitizen'] = df['SeniorCitizen'].fillna(0).astype(int)

    num_cols = df.select_dtypes(include=["number"]).columns
    df[num_cols] = df[num_cols].fillna(0)

    return df