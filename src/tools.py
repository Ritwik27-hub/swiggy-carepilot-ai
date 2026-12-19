"""Care-agent tools with explicit validation and policy-based calculations."""

from functools import lru_cache
import re

import pandas as pd

from src.predict import RISK_THRESHOLD, predict_one
from src.rag import retrieve

ORDER_PATTERN = re.compile(r"ORD\d{6}", re.IGNORECASE)


@lru_cache(maxsize=1)
def order_table():
    return pd.read_csv("data/processed/orders_clean.csv").set_index("order_id", drop=False)


def _lookup_order(order_id):
    if not isinstance(order_id, str) or not ORDER_PATTERN.fullmatch(order_id):
        return {"error": "Malformed order ID"}
    order_id = order_id.upper()
    orders = order_table()
    if order_id not in orders.index:
        return {"error": "Order not found"}
    row = orders.loc[order_id]
    return {"order_id": order_id, "city": row["city"], "payment_mode": row["payment_mode"],
            "promised_eta_min": int(row["promised_eta_min"]), "actual_delivery_min": int(row["actual_delivery_min"]),
            "delay_min": int(row["actual_delivery_min"] - row["promised_eta_min"]),
            "order_value_inr": int(row["order_value_inr"]), "membership_level": row["membership_level"]}


def get_order_details(order_id):
    """Look up a six-digit order ID and return its care-relevant details."""
    return _lookup_order(order_id)


def check_delay_compensation(order_id):
    """Apply policy P01 to the difference between actual and promised delivery."""
    details = _lookup_order(order_id)
    if "error" in details:
        return details
    delay = details["delay_min"]
    amount = 100 if delay >= 60 else 50 if delay >= 30 else 0
    return {"order_id": details["order_id"], "delay_min": delay, "compensation_inr": amount, "policy_id": "P01"}


def predict_refund_risk(order_id):
    """Score an existing order and compare it with the saved risk threshold."""
    details = _lookup_order(order_id)
    if "error" in details:
        return details
    row = order_table().loc[details["order_id"]].to_dict()
    probability = predict_one(row)
    return {"order_id": details["order_id"], "risk_probability": probability,
            "threshold": RISK_THRESHOLD, "flag": probability >= RISK_THRESHOLD}


def search_policy(query):
    """Retrieve the three most similar handbook sections."""
    return {"results": retrieve(query, k=3)}
