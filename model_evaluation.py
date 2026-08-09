"""
model_evaluation.py
===================
Evaluates trained regression models using standard metrics and
cross-validation to ensure robust performance estimates.

Metrics computed:
- R-squared (R2):    Proportion of variance explained (higher is better).
- MAE:               Mean Absolute Error (lower is better).
- MSE:               Mean Squared Error (lower is better).
- RMSE:              Root Mean Squared Error (lower is better, in target units).

Cross-validation (K-Fold) is also performed on the Gradient Boosting model to
provide a more reliable estimate of generalization performance.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             r2_score)
from sklearn.model_selection import cross_val_score


def evaluate(y_test, predictions: dict) -> pd.DataFrame:
    """Compute regression metrics for each model's test predictions."""
    metrics = []
    for name, pred in predictions.items():
        r2 = r2_score(y_test, pred)
        mae = mean_absolute_error(y_test, pred)
        mse = mean_squared_error(y_test, pred)
        rmse = np.sqrt(mse)
        metrics.append({
            'Model': name,
            'R2': round(r2, 4),
            'MAE': round(mae, 2),
            'MSE': round(mse, 2),
            'RMSE': round(rmse, 2),
        })
    results = pd.DataFrame(metrics).sort_values('R2', ascending=False)
    results.reset_index(drop=True, inplace=True)
    return results


def cross_validate(model, X, y, cv: int = 5) -> dict:
    """Run K-Fold cross-validation and return R2 & RMSE statistics."""
    r2_scores = cross_val_score(model, X, y, cv=cv,
                                scoring='r2', n_jobs=-1)
    rmse_scores = -cross_val_score(model, X, y, cv=cv,
                                   scoring='neg_root_mean_squared_error',
                                   n_jobs=-1)
    return {
        'cv_folds': cv,
        'r2_mean': r2_scores.mean(),
        'r2_std': r2_scores.std(),
        'rmse_mean': rmse_scores.mean(),
        'rmse_std': rmse_scores.std(),
        'r2_scores': r2_scores,
        'rmse_scores': rmse_scores,
    }


def feature_importance(model, feature_names: list) -> pd.DataFrame:
    """
    Extract feature importances from a tree-based model.
    Returns a sorted DataFrame of features by importance.
    """
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    else:
        # Fall back to coefficient magnitude for linear models
        coef = getattr(model, 'coef_', None)
        if coef is None:
            raise ValueError("Model does not expose feature importances "
                             "or coefficients.")
        importances = np.abs(coef)

    df = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances,
    }).sort_values('Importance', ascending=False).reset_index(drop=True)
    return df


if __name__ == '__main__':
    import data_preprocessing as dp
    import feature_engineering as fe
    import model_training as mt

    raw = dp.load_data()
    X_raw, y = dp.preprocess(raw)
    X = fe.create_features(X_raw)
    X_train, X_test, y_train, y_test = mt.split_data(X, y)
    models = mt.get_models()
    fitted, preds = mt.train_and_predict(models, X_train, y_train, X_test)

    print("\n=== Model Evaluation (test set) ===")
    results = evaluate(y_test, preds)
    print(results.to_string(index=False))

    # Cross-validation on Gradient Boosting
    gb_model = models['Gradient Boosting']
    print("\n=== Cross-Validation (Gradient Boosting, 5-fold) ===")
    cv = cross_validate(gb_model, X, y, cv=5)
    print(f"R2  mean={cv['r2_mean']:.4f} (+/- {cv['r2_std']:.4f})")
    print(f"RMSE mean={cv['rmse_mean']:.2f} (+/- {cv['rmse_std']:.2f})")

    # Feature importance
    print("\n=== Feature Importance (Gradient Boosting) ===")
    fi = feature_importance(fitted['Gradient Boosting'][1], list(X.columns))
    print(fi.head(10).to_string(index=False))
