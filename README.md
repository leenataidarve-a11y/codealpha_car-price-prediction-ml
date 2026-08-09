# 🚗 Car Price Prediction Using Machine Learning

A machine learning regression project that predicts the price of used cars based on important vehicle features such as brand goodwill, horsepower, engine size, mileage, year, kilometers driven, transmission, and fuel type.

The project demonstrates a complete real-world machine learning workflow including data preprocessing, feature engineering, multiple regression models, model evaluation, visualization, model saving, and price prediction using user-provided input.

---

## 📌 Problem Statement

The objective of this project is to build a machine learning system capable of predicting car prices based on vehicle specifications and usage information.

The project focuses on:

- Collecting and preparing car-related data.
- Using features such as brand goodwill, horsepower, mileage, engine size, and kilometers driven.
- Performing data preprocessing and handling missing values.
- Removing outliers using the IQR method.
- Encoding categorical variables.
- Creating meaningful engineered features.
- Training multiple regression models.
- Comparing model performance using evaluation metrics.
- Selecting the best-performing model.
- Saving the trained model for future predictions.
- Predicting car prices from new user-provided vehicle information.

---

## 🎯 Project Objectives

- Understand machine learning regression in a real-world application.
- Perform data cleaning and preprocessing using Pandas.
- Apply feature engineering to improve model performance.
- Train and compare multiple regression algorithms.
- Evaluate models using R², MAE, and RMSE.
- Prevent data leakage during feature engineering.
- Save and reuse a trained machine learning model.
- Build a simple command-line car price prediction system.

---

## 🛠️ Technologies Used

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **Matplotlib**
- **Joblib**

---

## 📊 Dataset

The project uses a car dataset containing vehicle specifications and pricing information.

### Main Features

| Feature | Description |
|---|---|
| `year` | Manufacturing year of the car |
| `horsepower` | Engine horsepower |
| `engine_size` | Engine size in liters |
| `mileage_kmpl` | Fuel efficiency in km/l |
| `km_driven` | Total kilometers driven |
| `transmission` | Manual or Automatic |
| `fuel_type` | Petrol, Hybrid, Diesel, or EV |
| `brand_goodwill` | Numerical representation of brand value |
| `price` | Target variable, representing car price |

---

# 🔄 Machine Learning Workflow

The project follows this workflow:

```text
Dataset
   ↓
Data Loading
   ↓
Data Inspection
   ↓
Missing Value Handling
   ↓
Outlier Removal
   ↓
Categorical Encoding
   ↓
Feature Engineering
   ↓
Train/Test Split
   ↓
Model Training
   ↓
Model Evaluation
   ↓
Best Model Selection
   ↓
Model Saving
   ↓
New User Input
   ↓
Price Prediction