"""
main.py
=======
End-to-end pipeline for the Car Price Prediction project.

Flow:
1. Generate (if needed) the synthetic car dataset.
2. Preprocess the data (clean, impute, remove outliers, encode).
3. Engineer additional features.
4. Split into train/test sets.
5. Train multiple regression models.
6. Evaluate models (metrics + cross-validation + feature importance).
7. Generate visualizations.
8. Print a final summary & save the best model.

Run:  py main.py
"""

import os

from sklearn.metrics import r2_score

import data_preprocessing as dp
import feature_engineering as fe
import model_evaluation as me
import model_training as mt
import visualize as viz


def ensure_dataset():
    """Generate the dataset if car_data.csv does not exist."""
    if not os.path.exists('car_data.csv'):
        print("Dataset not found. Generating synthetic car data...")
        import gendata
        gendata.generate_car_dataset(1000).to_csv('car_data.csv', index=False)
        print("Dataset generated.")


def predict_price(model, scaler, feature_names, feature_values):
    """
    Convenience function to predict a car price from raw feature values.
    `feature_values` should be a dict keyed by feature name.
    """
    import pandas as pd
    row = pd.DataFrame([feature_values])
    # Align columns to model's expected features, filling missing with 0
    row = row.reindex(columns=feature_names, fill_value=0)
    if scaler is not None:
        row_scaled = scaler.transform(row)
    else:
        row_scaled = row
    return model.predict(row_scaled)[0]


def main():
    print("=" * 60)
    print("CAR PRICE PREDICTION - END-TO-END PIPELINE")
    print("=" * 60)

    # 1. Ensure dataset exists
    ensure_dataset()

    # 2. Load raw data (before preprocessing, for plotting distributions)
    raw_df = dp.load_data()

    # 3. Preprocess
    X_raw, y = dp.preprocess(raw_df.copy())

    # 4. Feature engineering
    X = fe.create_features(X_raw)
    print(f"[Pipeline] Feature matrix shape after engineering: {X.shape}")

    # 5. Split data
    X_train, X_test, y_train, y_test = mt.split_data(X, y)

    # 6. Train models
    models = mt.get_models()
    fitted, predictions = mt.train_and_predict(models, X_train, y_train, X_test)

    # 7. Evaluate
    print("\n" + "=" * 60)
    print("MODEL EVALUATION (Hold-out Test Set)")
    print("=" * 60)
    results = me.evaluate(y_test, predictions)
    print(results.to_string(index=False))

    # Identify best model
    best_row = results.iloc[0]
    best_name = best_row['Model']
    print(f"\nBest model: {best_name} (R2={best_row['R2']})")

    # 8. Cross-validation on the best-performing ensemble model
    print("\n" + "=" * 60)
    print(f"CROSS-VALIDATION - {best_name}")
    print("=" * 60)
    best_model_obj = models[best_name]
    cv = me.cross_validate(best_model_obj, X, y, cv=5)
    print(f"R2  : {cv['r2_mean']:.4f} +/- {cv['r2_std']:.4f}")
    print(f"RMSE: {cv['rmse_mean']:.2f} +/- {cv['rmse_std']:.2f}")

    # 9. Feature importance from the best model (if tree-based)
    print("\n" + "=" * 60)
    print("FEATURE IMPORTANCE")
    print("=" * 60)
    try:
        fi_df = me.feature_importance(fitted[best_name][1], list(X.columns))
        print(fi_df.head(10).to_string(index=False))
    except ValueError as e:
        print(f"[Pipeline] Could not extract importance from {best_name}: {e}")
        fi_df = None

# 10. Generate plots
    viz.generate_all_plots(raw_df, X, y, y_test, predictions, fi_df, best_name)

    # 11. Final summary
    print("\n" + "=" * 60)
    print("PROJECT SUMMARY")
    print("=" * 60)
    print(f"Total samples after cleaning: {len(X)}")
    print(f"Number of features: {X.shape[1]}")
    print(f"Models compared: {', '.join(results['Model'])}")
    print(f"Best model: {best_name}")
    print(f"Best test R2: {best_row['R2']}")
    print(f"Best test RMSE: {best_row['RMSE']} USD")
    print(f"Cross-val R2: {cv['r2_mean']:.4f} +/- {cv['r2_std']:.4f}")
    print("\nPlots saved to ./plots/")
    print("PIPELINE COMPLETED SUCCESSFULLY.")


if __name__ == '__main__':
    main()
