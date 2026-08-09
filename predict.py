import joblib
import pandas as pd
import feature_engineering as fe


# Load trained model and preprocessing files
model = joblib.load("./models/best_model.pkl")
scaler = joblib.load("./models/scaler.pkl")
feature_columns = joblib.load("./models/feature_columns.pkl")


# Get the folder where predict.py is located
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_model.pkl"
)

SCALER_PATH = os.path.join(
    BASE_DIR,
    "models",
    "scaler.pkl"
)

FEATURE_PATH = os.path.join(
    BASE_DIR,
    "models",
    "feature_columns.pkl"
)


# Load trained model and preprocessing data
model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
feature_columns = joblib.load(FEATURE_PATH)


# -----------------------------------------
# Load trained model and preprocessing data
# -----------------------------------------

model = joblib.load("models/best_model.pkl")
scaler = joblib.load("models/scaler.pkl")
feature_columns = joblib.load("models/feature_columns.pkl")


print("=" * 50)
print("          CAR PRICE PREDICTION")
print("=" * 50)


# -----------------------------------------
# Get user input
# -----------------------------------------

year = int(input("Enter car year: "))

horsepower = float(
    input("Enter horsepower: ")
)

engine_size = float(
    input("Enter engine size (L): ")
)

mileage_kmpl = float(
    input("Enter mileage (kmpl): ")
)

km_driven = float(
    input("Enter kilometers driven: ")
)

transmission = input(
    "Enter transmission (Manual/Automatic): "
).strip().title()

fuel_type = input(
    "Enter fuel type (Petrol/Hybrid/Diesel/EV): "
).strip().title()

brand_goodwill = float(
    input("Enter brand goodwill (0.0 - 1.0): ")
)


# -----------------------------------------
# Validate input
# -----------------------------------------

if transmission not in ["Manual", "Automatic"]:
    raise ValueError(
        "Transmission must be Manual or Automatic."
    )

if fuel_type not in ["Petrol", "Hybrid", "Diesel", "Ev"]:
    raise ValueError(
        "Fuel type must be Petrol, Hybrid, Diesel or EV."
    )

if not 0 <= brand_goodwill <= 1:
    raise ValueError(
        "Brand goodwill must be between 0 and 1."
    )


# -----------------------------------------
# Create raw DataFrame
# -----------------------------------------

data = {
    "year": [year],
    "horsepower": [horsepower],
    "engine_size": [engine_size],
    "mileage_kmpl": [mileage_kmpl],
    "km_driven": [km_driven],
    "transmission": [transmission],
    "fuel_type": [fuel_type],
    "brand_goodwill": [brand_goodwill]
}

df = pd.DataFrame(data)


# -----------------------------------------
# Encode categorical variables
# Same logic as training
# -----------------------------------------

df["transmission_binary"] = df["transmission"].map(
    {
        "Manual": 0,
        "Automatic": 1
    }
)

df.drop("transmission", axis=1, inplace=True)


fuel_dummies = pd.get_dummies(
    df["fuel_type"],
    prefix="fuel",
    drop_first=True,
    dtype=int
)

df = pd.concat(
    [df, fuel_dummies],
    axis=1
)

df.drop("fuel_type", axis=1, inplace=True)


# -----------------------------------------
# Feature engineering
# -----------------------------------------

df = fe.create_features(df)


# -----------------------------------------
# Make sure feature columns match training
# -----------------------------------------

df = df.reindex(
    columns=feature_columns,
    fill_value=0
)


# -----------------------------------------
# Scale features
# -----------------------------------------

X_scaled = scaler.transform(df)


# -----------------------------------------
# Predict price
# -----------------------------------------

predicted_price = model.predict(X_scaled)[0]


# -----------------------------------------
# Display result
# -----------------------------------------

print()
print("=" * 50)
print("             PREDICTION RESULT")
print("=" * 50)

print(
    f"Estimated Car Price: ${predicted_price:,.2f}"
)

print("=" * 50)