import pandas as pd 

def map_binary_columns(s: pd.Series) -> pd.Series:

    vals = list(pd.Series(s.unique()).dropna().astype(str))
    valset = set(vals)

    if valset == {'Yes' , 'No'}:
        return s.map({'Yes': 1, 'No': 0})

    if valset == {'Female', 'Male'}:
        return s.map({'Female': 0, 'Male': 1})


    if len(vals) == 2:
        sorted_vals = sorted(vals)
        mapping = s.map({sorted_vals[0]: 0, sorted_vals[1]: 1})
        return s.astype(str).map(mapping).astype("Int64")

    return s 


def build_features(df: pd.DataFrame, target_col: str = 'Churn') -> pd.DataFrame:
    df= df.copy()
    print(f"Starting feature engineering...{df.shape[1]} columns")

    #find categorical columns "object types" exclude the target column
    object_cols = [c for c in df.select_dtypes(include='object').columns if c != target_col]
    num_cols = df.select_dtypes(include=["Int64", "float64"]).columns.to_list()

    print(f"Found {len(object_cols)} categorical columns and {len(num_cols)} numerical columns.")

    binary_cols = [c for c in object_cols if df[c].dropna().nunique() == 2]
    print(f"Found {len(binary_cols)} binary categorical columns.")

    categorical_cols = [c for c in object_cols if df[c].dropna().nunique() > 2]
    print(f"Found {len(categorical_cols)} categorical columns with more than 2 unique values.")

    if binary_cols:
        print(f"Mapping binary columns: {binary_cols}")
    if categorical_cols:
        print(f"Encoding categorical columns: {categorical_cols}")

    for c in binary_cols:
        original_data_type = df[c].dtype
        df[c] = map_binary_columns(df[c].astype(str))
        print(f"original data type of columns {c} was {original_data_type}, new data type is {df[c].dtype}")

    bool_cols = df.select_dtypes(include='bool').columns.to_list()
    if bool_cols:
        print(f"Mapping boolean columns: {bool_cols}")
        df[bool_cols] = df[bool_cols].astype(int)
        print(f"Converted boolean columns to int: {bool_cols}")

    if categorical_cols:
        df = pd.get_dummies(df, columns = categorical_cols, drop_first=True)
        original_shape = df.shape
        new_features = df.shape[1] - original_shape[1] + len(categorical_cols)
        print(f"created {new_features} new features from categorical columns: {categorical_cols}")

    return df