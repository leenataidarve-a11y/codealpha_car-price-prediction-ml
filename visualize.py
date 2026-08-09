"""
visualize.py
============
Creates Matplotlib visualizations to analyze the car price dataset
and evaluate model performance.

Plots generated:
1. Price distribution (histogram + KDE)
2. Correlation heatmap of numeric features
3. Actual vs Predicted scatter plots for each model
4. Residual distribution for the best model
5. Feature importance bar chart
6. Price vs key features (scatter with trend)

All plots are saved to the 'plots' directory.
"""

import os

import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for saving figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score

# Ensure plots directory exists
PLOT_DIR = 'plots'
os.makedirs(PLOT_DIR, exist_ok=True)


def save_fig(fig, filename: str):
    """Save a figure to the plots directory and close it."""
    path = os.path.join(PLOT_DIR, filename)
    fig.savefig(path, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print(f"[Visualize] Saved plot: {path}")


def plot_price_distribution(df: pd.DataFrame, price_col: str = 'price'):
    """Histogram + KDE of the target price."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(df[price_col], bins=40, density=True, alpha=0.6,
            color='steelblue', edgecolor='white', label='Histogram')
    df[price_col].plot.kde(ax=ax, color='darkred', lw=2, label='KDE')
    ax.set_title('Distribution of Car Prices')
    ax.set_xlabel('Price (USD)')
    ax.set_ylabel('Density')
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, 'price_distribution.png')


def plot_correlation_heatmap(df: pd.DataFrame):
    """Correlation heatmap of numeric features."""
    numeric_df = df.select_dtypes(include=[np.number])
    corr = numeric_df.corr()
    fig, ax = plt.subplots(figsize=(12, 9))
    im = ax.imshow(corr.values, cmap='coolwarm', aspect='auto')
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.values[i, j]:.2f}", ha='center',
                    va='center', fontsize=6, color='black')
    fig.colorbar(im, ax=ax)
    ax.set_title('Correlation Heatmap of Features')
    save_fig(fig, 'correlation_heatmap.png')


def plot_actual_vs_predicted(y_test, predictions: dict, best_name: str = None):
    """Scatter of actual vs predicted for each model."""
    n = len(predictions)
    cols = 2
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = np.atleast_1d(axes).ravel()

    for ax, (name, pred) in zip(axes, predictions.items()):
        ax.scatter(y_test, pred, alpha=0.5, s=20)
        r2 = r2_score(y_test, pred)
        color = 'green' if name == best_name else 'black'
        ax.plot([y_test.min(), y_test.max()],
                [y_test.min(), y_test.max()],
                'r--', lw=1, label='Perfect prediction')
        ax.set_title(f'{name} (R2={r2:.3f})', color=color)
        ax.set_xlabel('Actual Price')
        ax.set_ylabel('Predicted Price')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)

    # Hide any unused subplots
    for ax in axes[n:]:
        ax.axis('off')

    fig.suptitle('Actual vs Predicted Car Prices', fontsize=14)
    fig.tight_layout()
    save_fig(fig, 'actual_vs_predicted.png')


def plot_residuals(y_test, predictions: dict, best_name: str):
    """Histogram of residuals for the best model."""
    pred = predictions[best_name]
    residuals = y_test - pred
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(residuals, bins=40, color='purple', alpha=0.7, edgecolor='white')
    ax.axvline(0, color='red', lw=2, ls='--', label='Zero error')
    ax.set_title(f'Residual Distribution - {best_name}')
    ax.set_xlabel('Residual (Actual - Predicted)')
    ax.set_ylabel('Frequency')
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, 'residuals.png')


def plot_feature_importance(importance_df: pd.DataFrame, model_name: str,
                            top_n: int = 15):
    """Horizontal bar chart of feature importances."""
    df = importance_df.head(top_n).iloc[::-1]  # Reverse for ascending order
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(df['Feature'], df['Importance'], color='teal')
    ax.set_title(f'Feature Importance - {model_name}')
    ax.set_xlabel('Importance')
    ax.grid(alpha=0.3, axis='x')
    save_fig(fig, 'feature_importance.png')


def plot_price_vs_feature(df: pd.DataFrame, feature: str, price_series):
    """Scatter plot of price vs a single feature."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df[feature], price_series, alpha=0.5, s=15,
               color='darkorange')
    ax.set_title(f'Price vs {feature}')
    ax.set_xlabel(feature)
    ax.set_ylabel('Price')
    ax.grid(alpha=0.3)
    save_fig(fig, f'price_vs_{feature}.png')


def generate_all_plots(raw_df: pd.DataFrame, X, y, y_test, predictions: dict,
                       importance_df: pd.DataFrame, best_name: str):
    """Generate the full suite of plots."""
    print("\n=== Generating Visualizations ===")
    plot_price_distribution(raw_df)
    plot_correlation_heatmap(X)
    plot_actual_vs_predicted(y_test, predictions, best_name)
    plot_residuals(y_test, predictions, best_name)
    plot_feature_importance(importance_df, best_name)
    # Relationship plots for key engineered features
    plot_price_vs_feature(X, 'car_age', y)
    plot_price_vs_feature(X, 'horsepower', y)
    plot_price_vs_feature(X, 'brand_goodwill', y)
