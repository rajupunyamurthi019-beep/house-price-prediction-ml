"""
Reusable prediction function for the trained house-price pipeline.

Example:
    python -c "import pandas as pd; from src.predict import predict_house_price; \
print(predict_house_price(pd.DataFrame([{'SquareFeet': 2000, 'Bedrooms': 3, \
'Bathrooms': 2, 'YearBuilt': 2000, 'Neighborhood': 'Suburb'}])))"
"""

from pathlib import Path

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "house_price_model.joblib"


def predict_house_price(input_data: pd.DataFrame):
    """Return predicted prices for a DataFrame containing all model features."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run `python src/train.py` first."
        )

    model_bundle = joblib.load(MODEL_PATH)
    required_features = model_bundle["features"]
    missing = [column for column in required_features if column not in input_data.columns]
    if missing:
        raise ValueError(f"Missing input features: {missing}")

    return model_bundle["pipeline"].predict(input_data[required_features])
