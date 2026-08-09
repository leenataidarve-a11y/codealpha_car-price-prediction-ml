"""
gendata.py
==========
Generates a realistic synthetic car dataset for price prediction.

Creates `car_data.csv` with ~1000 records. The 'price' column is generated
using a realistic formula influenced by brand goodwill, horsepower, mileage,
engine size, age, fuel type, transmission, and kilometers driven.

The synthetic data mimics real-world relationships so a regression model can
learn meaningful patterns. A small amount of noise is added to simulate the
unpredictability of real used-car markets.
"""

import numpy as np
import pandas as pd

# Set a seed for reproducibility
np.random.seed(42)


def generate_car_dataset(n_rows: int = 1000) -> pd.DataFrame:
    """Generate a synthetic car dataset with realistic feature relationships."""

    # Brand goodwill scores (higher = premium brand reputation)
    brands = {
        'Toyota':  0.55, 'Honda':  0.52, 'Ford':   0.50,
        'BMW':     0.85, 'Audi':   0.80, 'Mercedes': 0.90,
        'Tesla':   0.95, 'Hyundai': 0.45, 'Kia':    0.40,
        'Chevrolet': 0.48, 'Nissan': 0.47, 'Volkswagen': 0.60,
    }
    brand_names = list(brands.keys())
    brand_goodwill = np.array([brands[b] for b in brand_names])

    # Randomly assign brands (weighted toward mainstream brands)
    # Use a non-uniform distribution to make it realistic
    probabilities = np.array([1.0, 1.0, 0.9, 0.6, 0.6, 0.5,
                              0.5, 0.9, 0.9, 0.8, 0.8, 0.7])
    probabilities = probabilities / probabilities.sum()
    chosen_brands = np.random.choice(brand_names, size=n_rows, p=probabilities)
    chosen_score = np.array([brands[b] for b in chosen_brands])

    # Manufacturing years (cars from 2000 to 2024)
    current_year = 2025
    year = np.random.randint(2000, 2025, size=n_rows)

    # Horsepower - premium/newer cars tend to have more
    base_hp = np.random.normal(150, 40, n_rows).clip(60, 600)
    hp = base_hp + chosen_score * 80 + (2025 - year) * 1.5
    hp = hp.clip(60, 620).round(1)

    # Fuel economy (km per liter) - inversely related to horsepower & engine size
    mileage_kmpl = (np.random.normal(18, 5, n_rows) - (hp - 150) * 0.008
                    - chosen_score * 3).clip(5, 30).round(1)

    # Engine size (liters) - correlated with horsepower
    engine_size = (1.2 + (hp - 60) / 150 + np.random.normal(0, 0.3, n_rows)).clip(1.0, 6.5).round(2)

    # Fuel type based on brand (EV for Tesla, otherwise ICE)
    fuel_type = np.random.choice(['Petrol', 'Diesel', 'Hybrid', 'EV'],
                                 size=n_rows, p=[0.45, 0.30, 0.15, 0.10])
    # Override: Tesla = EV
    for i in range(n_rows):
        if chosen_brands[i] == 'Tesla':
            fuel_type[i] = 'EV'

    # Transmission
    transmission = np.random.choice(['Manual', 'Automatic'], size=n_rows, p=[0.45, 0.55])

    # Kilometers driven - higher for older cars
    km_driven = ((2025 - year) * np.random.uniform(8000, 20000, n_rows)).round(0)

    # Number of previous owners
    ownership = np.random.randint(0, 5, size=n_rows)

    # ------------------------------------------------------------
    # Target: Price (in USD) - built from realistic relationships
    # ------------------------------------------------------------
    base_price = 5000.0
    # Brand goodwill adds premium
    price = base_price + chosen_score * 25000
    # Newer cars cost more
    price += (2025 - year) * 900
    # Horsepower adds value
    price += hp * 30
    # Better fuel economy adds some value
    price += mileage_kmpl * 150
    # Engine size adds value
    price += engine_size * 2500
    # EV premium
    price += np.where(fuel_type == 'EV', 8000, 0)
    price += np.where(fuel_type == 'Hybrid', 3000, 0)
    # Automatic transmission premium
    price += np.where(transmission == 'Automatic', 2000, 0)
    # Kilometers driven reduce value (depreciation)
    price -= km_driven * 0.15
    # More owners reduce value
    price -= ownership * 2500

    # Add multiplicative noise to simulate market unpredictability
    noise = np.random.normal(0, 0.12, n_rows)
    price = price * (1 + noise)

    # Ensure positive prices and round
    price = np.clip(price, 1500, None).round(0)

    # Assemble DataFrame
    df = pd.DataFrame({
        'brand': chosen_brands,
        'brand_goodwill': chosen_score,
        'year': year,
        'horsepower': hp,
        'mileage_kmpl': mileage_kmpl,
        'engine_size': engine_size,
        'fuel_type': fuel_type,
        'transmission': transmission,
        'km_driven': km_driven,
        'ownership': ownership,
        'price': price,
    })

    # Introduce a few missing values to demonstrate preprocessing
    missing_mask = np.random.rand(n_rows) < 0.02
    df.loc[missing_mask, 'horsepower'] = np.nan
    missing_mask2 = np.random.rand(n_rows) < 0.02
    df.loc[missing_mask2, 'mileage_kmpl'] = np.nan

    return df


if __name__ == '__main__':
    df = generate_car_dataset(1000)
    df.to_csv('car_data.csv', index=False)
    print('Generated car_data.csv with', len(df), 'rows')
    print('\nFirst 5 rows:')
    print(df.head())
    print('\nData types:')
    print(df.dtypes)
    print('\nMissing values:')
    print(df.isnull().sum())
    print('\nPrice statistics:')
    print(df['price'].describe())
