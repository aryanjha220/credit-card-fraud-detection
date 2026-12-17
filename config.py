"""
config.py - settings shared by every script in the project.

Keeping paths and feature names in ONE place means train.py and app.py can
never disagree about them (a very common source of bugs in ML projects).
"""
from pathlib import Path

# Folder that contains this file -> works no matter where you run the command from
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "transactions.csv"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"
RESULTS_PATH = OUTPUTS_DIR / "results.json"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
BEST_MODEL_PATH = MODELS_DIR / "best_model.pkl"

# The column we want to predict: 0 = legitimate, 1 = fraud
TARGET = "is_fraud"

# The input columns (order matters! The model expects them in this order)
FEATURES = [
    "amount",                     # transaction amount in USD
    "hour",                       # hour of day (0-23)
    "distance_from_home_km",      # distance between purchase and cardholder's home
    "distance_from_last_txn_km",  # distance from the previous transaction
    "ratio_to_median_purchase",   # amount / the customer's usual (median) purchase
    "txn_count_last_24h",         # number of transactions in the last 24 hours
    "is_online",                  # 1 = online / card-not-present purchase
    "used_chip",                  # 1 = chip was used
    "used_pin",                   # 1 = PIN was entered
    "is_foreign",                 # 1 = merchant is in a foreign country
]

# Display names used for models in the saved files and in the UI
MODEL_NAMES = ["Logistic Regression", "Random Forest", "XGBoost"]


def model_path(name: str) -> Path:
    """File path for a model, e.g. 'Random Forest' -> models/random_forest.pkl"""
    return MODELS_DIR / f"{name.lower().replace(' ', '_')}.pkl"
