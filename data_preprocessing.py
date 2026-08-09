"""
data_preprocessing.py
=====================
Handles loading, cleaning, and preprocessing of the car dataset.

Steps performed:
1. Load the raw CSV into a Pandas DataFrame.
2. Inspect and report basic dataset info (shape, dtypes, missing values).
3. Handle missing values (impute with median for numeric columns).
4. Remove outliers using the Interquartile Range (IQR) method.
5. Encode categorical variables (binary for transmission, one-hot for
   fuel type, and numeric brand_goodwill for brand).
6. Split features (X) and target (y = price).
"""

import os

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def load_data(path: str = 'car_data.csv') -> pd.DataFrame:
    """Load the CSV dataset into a DataFrame."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at '{path}'. "
                                "Run gendata.py first to create it.")
    df = pd.read_csv(path)
    print(f"[Preprocessing] Loaded {len(df)} rows from {path}")
    return df


def report_missing(df: pd.DataFrame) -> None:
    """Print a summary of missing values."""
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("[Preprocessing] No missing values found.")
    else:
        print("[Preprocessing] Missing values per column:")
        print(missing)


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Impute missing numeric values with the column median."""
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"[Preprocessing] Imputed '{col}' with median = {median_val:.2f}")
    return df


def remove_outliers(df: pd.DataFrame, columns: list, multiplier: float = 1.5,
                    inplace: bool = True) -> pd.DataFrame:
    """
    Remove outliers from specified numeric columns using the IQR method.
    Rows are removed if any value in the given columns falls outside
    [Q1 - multiplier*IQR, Q3 + multiplier*IQR].
    """
    df = df.copy() if not inplace else df
    before = len(df)
    for col in columns:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - multiplier * iqr
        upper = q3 + multiplier * iqr
        df = df[(df[col] >= lower) & (df[col] <= upper)]
    removed = before - len(df)
    print(f"[Preprocessing] Removed {removed} outliers "
          f"({removed/before*100:.1f}%) from {len(columns)} columns.")
    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Encode categorical features:
    - 'transmission': binary mapping (Manual=0, Automatic=1).
    - 'fuel_type': One-Hot Encoding (drop first to avoid multicollinearity).
    - 'brand': dropped; the numeric 'brand_goodwill' captures brand info.
    """
    # Transmission: binary mapping
    df['transmission_binary'] = df['transmission'].map(
        {'Manual': 0, 'Automatic': 1})
    df.drop('transmission', axis=1, inplace=True)

    # Fuel type: One-Hot Encoding
    fuel_dummies = pd.get_dummies(df['fuel_type'], prefix='fuel',
                                  drop_first=True, dtype=int)
    df = pd.concat([df, fuel_dummies], axis=1)
    df.drop('fuel_type', axis=1, inplace=True)

    # Brand: drop the string column; brand_goodwill already captures it numerically
    if 'brand' in df.columns:
        df.drop('brand', axis=1, inplace=True)

    print("[Preprocessing] Encoded categorical variables "
          "(transmission binary, fuel_type one-hot).")
    return df


def preprocess(raw_df: pd.DataFrame, target: str = 'price') -> tuple:
    """
    Full preprocessing pipeline.
    Returns (X, y) where X is the feature matrix and y is the target series.
    """
    df = raw_df.copy()

    # Report and handle missing values
    report_missing(df)
    df = handle_missing_values(df)

    # Remove outliers on key numeric features + target
    numeric_outlier_cols = ['horsepower', 'mileage_kmpl', 'engine_size',
                            'km_driven', 'price']
    df = remove_outliers(df, numeric_outlier_cols)

    # Encode categorical variables
    df = encode_categorical(df)

    # Separate features and target
    y = df[target]
    X = df.drop(target, axis=1)

    print(f"[Preprocessing] Final feature matrix shape: {X.shape}")
    print(f"[Preprocessing] Feature columns: {list(X.columns)}")
    return X, y


if __name__ == '__main__':
    raw = load_data()
    X, y = preprocess(raw)
    print("\nX head:")
    print(X.head())
    print("\nTarget statistics:")
    print(y.describe())
