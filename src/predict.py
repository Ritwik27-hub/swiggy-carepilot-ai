"""Load versioned refund models and score cleaned orders."""

from functools import lru_cache

import joblib
import pandas as pd

from src.features import build_features

RISK_THRESHOLD = 0.2


@lru_cache(maxsize=2)
def load_model(version="v2"):
    """Load a saved model version from the repository."""
    if version not in {"v1", "v2"}:
        raise ValueError("Version must be v1 or v2")
    return joblib.load(f"models/model_{version}.pkl")


@lru_cache(maxsize=1)
def customer_segments():
    return pd.read_csv("data/processed/customer_segments.csv").set_index("customer_id")["segment"].to_dict()


def prepare_orders(orders):
    """Build the same features used in training and look up customer segments."""
    features = build_features(orders)
    features["segment"] = features["customer_id"].map(customer_segments()).fillna("Unknown")
    return features


def predict_one(order_dict):
    """Return the refund probability for one cleaned order."""
    features = prepare_orders(pd.DataFrame([order_dict]))
    return float(load_model().predict_proba(features)[0, 1])


def predict_batch(input_csv, output_csv):
    """Score a cleaned-order CSV, save flags and return its probabilities."""
    orders = pd.read_csv(input_csv)
    probabilities = load_model().predict_proba(prepare_orders(orders))[:, 1]
    result = orders.copy()
    result["risk_probability"] = probabilities
    result["risk_flag"] = probabilities >= RISK_THRESHOLD
    result.to_csv(output_csv, index=False)
    return probabilities
