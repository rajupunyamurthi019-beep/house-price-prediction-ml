
"""
HOUSE PRICE PREDICTION
Complete Machine Learning Training Script

Workflow:
1. Separate X and y
2. Train-test split
3. Feature engineering and preprocessing
4. Algorithm training
5. Transform test data
6. Model prediction
7. Model evaluation
8. Save the best complete pipeline
"""

from pathlib import Path
import json
import joblib

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. PROJECT PATHS
# ============================================================

# Find the main project directory.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Dataset path.
DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "housing_price_dataset.csv"
)

# Output directories.
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"

# Create directories if they do not exist.
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "house_price_model.joblib"


# ============================================================
# 2. LOAD DATASET
# ============================================================

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset not found: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH)

print("\nOriginal Dataset Shape:", df.shape)


# Required dataset columns.
required_columns = [
    "SquareFeet",
    "Bedrooms",
    "Bathrooms",
    "Neighborhood",
    "YearBuilt",
    "Price"
]

# Check required columns.
missing_columns = set(required_columns) - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

# Keep only the columns required for our project.
df = df[required_columns].copy()


# ============================================================
# 3. BASIC DATA CLEANING
# ============================================================

# Convert numerical columns into numeric data types.
numeric_columns = [
    "SquareFeet",
    "Bedrooms",
    "Bathrooms",
    "YearBuilt",
    "Price"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(
        df[column],
        errors="coerce"
    )

# Remove rows where target Price is missing.
df = df.dropna(subset=["Price"])

# Remove zero and negative house prices.
df = df[df["Price"] > 0]

# Remove duplicate records.
df = df.drop_duplicates()

# Clean whitespace in categorical values.
df["Neighborhood"] = df["Neighborhood"].apply(
    lambda value: value.strip()
    if isinstance(value, str)
    else value
)

# Save cleaned data.
df.to_csv(
    PROCESSED_DIR / "cleaned_housing_data.csv",
    index=False
)

print("\nData Cleaning Completed!")
print("Cleaned Dataset Shape:", df.shape)


# ============================================================
# STEP 1: SEPARATE INPUT FEATURES (X) AND TARGET (y)
# ============================================================

# X = Input features.
# y = Target variable.

X = df.drop(columns=["Price"])
y = df["Price"]

print("\nSTEP 1: X and y separation completed.")

print("X Shape:", X.shape)
print("y Shape:", y.shape)


# ============================================================
# STEP 2: TRAIN-TEST SPLIT
# ============================================================

# Divide the dataset into:
# 80% Training data
# 20% Testing data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

print("\nSTEP 2: Train-Test Split Completed.")

print("X_train:", X_train.shape)
print("X_test:", X_test.shape)
print("y_train:", y_train.shape)
print("y_test:", y_test.shape)


# ============================================================
# STEP 3: FEATURE ENGINEERING AND PREPROCESSING
# ============================================================

# Identify numerical and categorical features.

numerical_features = [
    "SquareFeet",
    "Bedrooms",
    "Bathrooms",
    "YearBuilt"
]

categorical_features = [
    "Neighborhood"
]


# ---------------- NUMERICAL PIPELINE ----------------

# Step A: Fill missing numerical values using median.
# Step B: Scale numerical values.

numerical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


# ---------------- CATEGORICAL PIPELINE ----------------

# Step A: Fill missing categorical values.
# Step B: Convert text categories into numerical columns.

categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        )
    ]
)


# ---------------- COLUMN TRANSFORMER ----------------

# Apply different preprocessing pipelines
# to different groups of columns.

preprocessor = ColumnTransformer(
    transformers=[
        (
            "numerical",
            numerical_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)


# Fit preprocessing using training data only.
# Transform training data.

X_train_trans = preprocessor.fit_transform(X_train)

# Our target y_train is already numeric.
# Therefore, no target transformation is needed.

y_train_trans = y_train

print("\nSTEP 3: Feature Engineering Completed.")

print(
    "Transformed Training Features:",
    X_train_trans.shape
)


# ============================================================
# STEP 4: TRAIN MACHINE LEARNING ALGORITHMS
# ============================================================

# Define regression algorithms.

models = {

    "Linear Regression": LinearRegression(),

    "Decision Tree": DecisionTreeRegressor(
        max_depth=12,
        min_samples_leaf=5,
        random_state=42
    ),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    )
}


# Store trained models.
trained_models = {}

print("\nSTEP 4: Model Training Started.")

for model_name, model in models.items():

    print(f"\nTraining {model_name}...")

    # Train model using transformed training data.
    model.fit(
        X_train_trans,
        y_train_trans
    )

    trained_models[model_name] = model

    print(f"{model_name} training completed.")


# ============================================================
# STEP 5: TRANSFORM TEST DATA
# ============================================================

# Use the SAME fitted preprocessor.
# Do not fit again on test data.

X_test_trans = preprocessor.transform(X_test)

print("\nSTEP 5: Test Data Transformation Completed.")

print(
    "Transformed Test Features:",
    X_test_trans.shape
)


# ============================================================
# STEP 6: MODEL PREDICTION
# ============================================================

predictions = {}

print("\nSTEP 6: Model Predictions Started.")

for model_name, model in trained_models.items():

    # Predict using transformed test features.
    y_pred = model.predict(X_test_trans)

    predictions[model_name] = y_pred

    print(f"{model_name} prediction completed.")


# ============================================================
# STEP 7: MODEL EVALUATION
# ============================================================

evaluation_results = []

print("\nSTEP 7: Model Evaluation Started.")

for model_name, y_pred in predictions.items():

    # Calculate Mean Absolute Error.
    mae = mean_absolute_error(
        y_test,
        y_pred
    )

    # Calculate Root Mean Squared Error.
    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    # Calculate R2 Score.
    r2 = r2_score(
        y_test,
        y_pred
    )

    evaluation_results.append({
        "Model": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2 Score": r2
    })


# Convert results into DataFrame.
evaluation_df = pd.DataFrame(
    evaluation_results
)

# Lowest RMSE is selected as the best model.
evaluation_df = evaluation_df.sort_values(
    by="RMSE",
    ascending=True
)

print("\nMODEL COMPARISON RESULTS")
print(evaluation_df.to_string(index=False))


# Save model comparison results.
evaluation_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)


# ============================================================
# 8. SELECT BEST MODEL
# ============================================================

best_model_name = evaluation_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

print("\nBest Model Selected:", best_model_name)


# ============================================================
# 9. BUILD THE COMPLETE PIPELINE
# ============================================================

# Combine preprocessing and the selected algorithm.
# This pipeline accepts raw input data and performs
# preprocessing before making predictions.

final_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", best_model)
    ]
)


# ============================================================
# 10. SAVE THE COMPLETE MODEL USING JOBLIB
# ============================================================

# Store feature information for future predictions.
feature_ranges = {}

for column in numerical_features:

    feature_ranges[column] = {
        "min": float(X[column].min()),
        "max": float(X[column].max()),
        "median": float(X[column].median())
    }


# Store all required information in one dictionary.
model_bundle = {
    "pipeline": final_pipeline,
    "model_name": best_model_name,
    "features": X.columns.tolist(),
    "numerical_features": numerical_features,
    "categorical_features": categorical_features,
    "neighborhoods": sorted(
        X["Neighborhood"].dropna().unique().tolist()
    ),
    "feature_ranges": feature_ranges
}


# Save the trained model bundle.
joblib.dump(
    model_bundle,
    MODEL_PATH
)

print("\nModel saved successfully!")
print("Saved Location:", MODEL_PATH)


# ============================================================
# 11. SAVE METRICS AND TEST PREDICTIONS
# ============================================================

# Save evaluation metrics as JSON.
metrics = evaluation_df.to_dict(
    orient="records"
)

with open(
    REPORT_DIR / "model_metrics.json",
    "w"
) as file:

    json.dump(metrics, file, indent=4)


# Save actual and predicted prices of the best model.
best_predictions = predictions[best_model_name]

prediction_df = pd.DataFrame({
    "Actual_Price": y_test.to_numpy(),
    "Predicted_Price": best_predictions
})

prediction_df.to_csv(
    REPORT_DIR / "test_predictions.csv",
    index=False
)


# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 55)
print("HOUSE PRICE PREDICTION COMPLETED")
print("=" * 55)

print("\nSelected Model:", best_model_name)

print("\nBest Model Metrics:")

print(
    evaluation_df[
        evaluation_df["Model"] == best_model_name
    ].to_string(index=False)
)

print("\nGenerated Files:")
print("- models/house_price_model.joblib")
print("- reports/model_comparison.csv")
print("- reports/model_metrics.json")
print("- reports/test_predictions.csv")
print("- data/processed/cleaned_housing_data.csv")

print("\nTraining Process Completed Successfully!")
