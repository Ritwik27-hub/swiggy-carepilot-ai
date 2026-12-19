"""Group customers by ordering behaviour and save the fitted segmenter."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.data import markdown_table

SEGMENT_FEATURES = ["orders_last_90d", "avg_order_value_inr", "customer_tenure_days"]


def fit_segments(orders):
    """Return customer mapping, profiles, evaluation and fitted segmenter."""
    customers = orders.groupby("customer_id", as_index=False)[SEGMENT_FEATURES].first()
    scaler = StandardScaler()
    scaled = scaler.fit_transform(customers[SEGMENT_FEATURES])
    scores = []
    for k in range(2, 7):
        model = KMeans(n_clusters=k, random_state=42, n_init=10).fit(scaled)
        scores.append({"K": k, "inertia": model.inertia_, "silhouette": silhouette_score(scaled, model.labels_)})
    scores = pd.DataFrame(scores)
    best_k = int(scores.loc[scores["silhouette"].idxmax(), "K"])
    model = KMeans(n_clusters=best_k, random_state=42, n_init=10).fit(scaled)
    customers["cluster"] = model.labels_
    profile = customers.groupby("cluster")[SEGMENT_FEATURES].mean()
    # Names describe relative differences in the fitted customer profiles.
    order_rank = profile["orders_last_90d"].rank(method="first").astype(int)
    value_rank = profile["avg_order_value_inr"].rank(method="first").astype(int)
    if best_k == 3:
        frequent = order_rank.idxmax()
        high_value = value_rank.drop(frequent).idxmax()
        names = {i: ("Frequent regulars" if i == frequent else "High-value customers" if i == high_value
                     else "Occasional customers") for i in profile.index}
    else:
        names = {i: f"Frequency {order_rank[i]} / Value {value_rank[i]}" for i in profile.index}
    customers["segment"] = customers["cluster"].map(names)
    mapping = customers[["customer_id", "segment"]].copy()
    joined = orders.merge(mapping, on="customer_id", validate="many_to_one")
    profiles = customers.groupby("segment").agg(customers=("customer_id", "size"),
        orders_last_90d=("orders_last_90d", "mean"), avg_order_value_inr=("avg_order_value_inr", "mean"),
        customer_tenure_days=("customer_tenure_days", "mean")).reset_index()
    rates = joined.groupby("segment")["refund_requested"].mean()
    profiles["refund_rate"] = profiles["segment"].map(rates)
    return joined, mapping, profiles, scores, {"scaler": scaler, "kmeans": model, "names": names, "features": SEGMENT_FEATURES}


def save_segments():
    orders = pd.read_csv("data/processed/orders_features.csv")
    joined, mapping, profiles, scores, segmenter = fit_segments(orders)
    joined.to_csv("data/processed/orders_model.csv", index=False)
    mapping.to_csv("data/processed/customer_segments.csv", index=False)
    joblib.dump(segmenter, "models/segmenter.pkl")
    k = segmenter["kmeans"].n_clusters
    report = ["# Modelling report", "## Customer segmentation", markdown_table(scores),
              f"K={k} has the highest silhouette score. Inertia decreases as more clusters are added, so silhouette helps balance separation and compactness. Segment names describe the observed order frequency and average value.",
              "### Segment profiles", markdown_table(profiles)]
    Path("docs/modelling_report.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    save_segments()
