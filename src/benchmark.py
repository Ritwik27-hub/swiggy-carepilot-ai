"""Compare single-order and batch inference on the same cleaned orders."""

from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from src.predict import load_model, predict_batch, predict_one, prepare_orders


def benchmark():
    orders = pd.read_csv("data/processed/orders_clean.csv").drop(columns="refund_requested")
    sample = orders.head(20)
    single = np.array([predict_one(row) for row in sample.to_dict("records")])
    vectorized = load_model().predict_proba(prepare_orders(sample))[:, 1]
    difference = float(np.max(np.abs(single - vectorized)))
    assert difference <= 1e-9, difference

    start = perf_counter()
    for row in orders.head(100).to_dict("records"):
        predict_one(row)
    single_ms = (perf_counter() - start) * 1000 / 100
    with TemporaryDirectory() as temp:
        source, output = Path(temp) / "orders.csv", Path(temp) / "predictions.csv"
        orders.to_csv(source, index=False)
        start = perf_counter()
        probabilities = predict_batch(source, output)
        batch_ms = (perf_counter() - start) * 1000
        saved = pd.read_csv(output)["risk_probability"].to_numpy()
        assert np.max(np.abs(saved - probabilities)) <= 1e-6
    return {"single_average_ms": single_ms, "batch_total_ms": batch_ms,
            "batch_orders": len(orders), "batch_per_order_ms": batch_ms / len(orders),
            "max_in_memory_difference": difference}


if __name__ == "__main__":
    print(benchmark())
