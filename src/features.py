"""Create reusable order features for modelling and prediction."""

import pandas as pd


DISTANCE_BINS = [float("-inf"), 3, 7, 10, float("inf")]
DISTANCE_LABELS = ["short", "medium", "long", "very_long"]
MEMBERSHIP_CODES = {"Basic": 0, "Silver": 1, "Gold": 2}
NOMINAL_COLUMNS = ["city_tier", "cuisine_category", "payment_mode", "weather"]
NOMINAL_LEVELS = {
    "city_tier": ["Metro", "Tier-2"],
    "cuisine_category": ["North Indian", "South Indian", "Biryani", "Fast Food", "Desserts", "Chinese"],
    "payment_mode": ["UPI", "Card", "Cash on Delivery", "Wallet"],
    "weather": ["Clear", "Rain"],
}


def build_features(df):
    """Add date, delivery, value, distance and categorical features."""
    features = df.copy()
    features["order_date"] = pd.to_datetime(features["order_date"])
    features["order_month"] = features["order_date"].dt.month
    features["order_dayofweek"] = features["order_date"].dt.dayofweek
    features["is_weekend"] = features["order_dayofweek"] >= 5
    features["delay_min"] = features["actual_delivery_min"] - features["promised_eta_min"]
    features["delay_ratio"] = features["delay_min"] / features["promised_eta_min"]
    features["value_per_item"] = features["order_value_inr"] / features["items_count"]
    features["distance_band"] = pd.cut(features["delivery_distance_km"], bins=DISTANCE_BINS,
                                       labels=DISTANCE_LABELS, right=True)
    features["membership_level_code"] = features["membership_level"].map(MEMBERSHIP_CODES)
    for column, levels in NOMINAL_LEVELS.items():
        features[column] = pd.Categorical(features[column], categories=levels)
    features = pd.get_dummies(features, columns=NOMINAL_COLUMNS, dtype=int)
    return features


if __name__ == "__main__":
    clean_orders = pd.read_csv("data/processed/orders_clean.csv")
    build_features(clean_orders).to_csv("data/processed/orders_features.csv", index=False)
