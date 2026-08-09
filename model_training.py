"""
model_training.py
=================
Trains multiple regression models on the car price dataset and compares
their performance.

Models trained:
1. Linear Regression          - Baseline linear model.
2. Ridge Regression           - Linear with L2 regularization.
3. Lasso Regression           - Linear with L1 regularization (feature selection).
4. Random Forest Regressor    - Ensemble of decision trees.
5. Gradient Boosting Regressor - Sequential boosting ensemble.

A StandardScaler is applied to features for the linear models since they are
sensitive to differing feature scales. Tree-based models are scale-invariant
but scaling does not harm them.

The train/test split is fixed (random_state=42) for reproducibility.
"""
import os
import joblib
import numpy as np

from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split




def get_models() -> dict:
    """Return a dictionary of regression models to train."""
    return {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=10.0),
        'Lasso Regression': Lasso(alpha=100.0, max_iter=10000),
        'Random Forest': RandomForestRegressor(
            n_estimators=300, random_state=42, n_jobs=-1),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=300, learning_rate=0.05, random_state=42),
    }


def split_data(X, y, test_size: float = 0.2, random_state: int = 42):
    """Split data into train and test sets."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state)
    print(f"[Model Training] Train size: {X_train.shape[0]} | "
          f"Test size: {X_test.shape[0]}")
    return X_train, X_test, y_train, y_test


def train_and_predict(
    models: dict,
    X_train,
    y_train,
    X_test,
    scale: bool = True
):
    """
    Train each model and return:
    - fitted_models: dict of {name: fitted_scaler_and_model}
    - predictions: dict of {name: np.ndarray of test predictions}
    """

    fitted_models = {}
    predictions = {}

    # Scale features
    scaler = StandardScaler() if scale else None

    if scaler is not None:
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
    else:
        X_train_scaled = X_train
        X_test_scaled = X_test

    # Train all models
    for name, model in models.items():

        model.fit(X_train_scaled, y_train)

        pred = model.predict(X_test_scaled)

        fitted_models[name] = (
            scaler if scaler is not None else None,
            model
        )

        predictions[name] = pred

        print(f"[Model Training] Trained '{name}'.")

    # Save the best model
    os.makedirs("models", exist_ok=True)

    gb_scaler, gb_model = fitted_models["Gradient Boosting"]

    joblib.dump(
        gb_model,
        "models/best_model.pkl"
    )

    joblib.dump(
        gb_scaler,
        "models/scaler.pkl"
    )

    # Save exact feature order
    joblib.dump(
        list(X_train.columns),
        "models/feature_columns.pkl"
    )

    print("[Model Training] Saved best model to models/best_model.pkl")
    print("[Model Training] Saved scaler to models/scaler.pkl")
    print("[Model Training] Saved feature columns to models/feature_columns.pkl")

    return fitted_models, predictions


if __name__ == '__main__':
    import data_preprocessing as dp
    import feature_engineering as fe
    from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

    raw = dp.load_data()
    X_raw, y = dp.preprocess(raw)
    X = fe.create_features(X_raw)
    X_train, X_test, y_train, y_test = split_data(X, y)
    models = get_models()
    fitted, preds = train_and_predict(models, X_train, y_train, X_test)

    print("\n=== Quick model comparison (test set) ===")
    for name, pred in preds.items():
        r2 = r2_score(y_test, pred)
        mae = mean_absolute_error(y_test, pred)
        rmse = np.sqrt(mean_squared_error(y_test, pred))
        print(f"{name:22s} | R2={r2:.4f} | MAE={mae:.2f} | RMSE={rmse:.2f}")
