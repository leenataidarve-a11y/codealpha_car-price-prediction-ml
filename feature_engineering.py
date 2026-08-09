"""
feature_engineering.py
======================
Creates new, more informative features from the raw data to improve
model performance. Engineered features capture relationships that
raw columns alone may not express linearly.

Features created:
- car_age:           How old the car is (years).
- power_index:       Combined score of horsepower & engine size.
- efficiency_score:  Fuel economy relative to engine size.
- depreciation_rate: Expected annual depreciation based on brand goodwill.
- maintenance_cost:  Estimated annual maintenance based on age & brand.
- brand_premium:     Interaction between brand goodwill and age.
- size_hp_ratio:     Engine size per unit horsepower.

NOTE: Features that depend on the target (e.g., price_per_km) are avoided
to prevent data leakage.
"""

import numpy as np
import pandas as pd


def create_features(df: pd.DataFrame, current_year: int = 2025) -> pd.DataFrame:
    """Add engineered features to the DataFrame and return a new copy."""
    df = df.copy()

    # Car age
    df['car_age'] = current_year - df['year']

    # Power index: combines horsepower and engine size
    df['power_index'] = df['horsepower'] / df['engine_size']

    # Efficiency score: kmpl relative to engine size (higher = more efficient)
    df['efficiency_score'] = df['mileage_kmpl'] / df['engine_size']

    # Depreciation rate: premium brands depreciate slower
    # Lower goodwill -> higher depreciation
    df['depreciation_rate'] = 0.20 - 0.12 * df['brand_goodwill']

    # Maintenance cost estimate: older cars & lower goodwill cost more to maintain
    df['maintenance_cost'] = (df['car_age'] * 150 +
                              (1 - df['brand_goodwill']) * 500)

    # Brand premium interaction: goodwill effect grows with newness
    df['brand_premium'] = df['brand_goodwill'] * np.maximum(0, 6 - df['car_age'])

    # Size to horsepower ratio
    df['size_hp_ratio'] = df['engine_size'] / np.maximum(df['horsepower'], 1)

    print("[Feature Engineering] Added 7 engineered features.")
    return df


if __name__ == '__main__':
    import data_preprocessing as dp
    raw = dp.load_data()
    df = dp.handle_missing_values(raw.copy())
    df = create_features(df)
    print("\nEngineered feature columns:")
    print(df[['car_age', 'power_index', 'efficiency_score',
              'depreciation_rate', 'maintenance_cost',
              'brand_premium', 'size_hp_ratio']].head())
