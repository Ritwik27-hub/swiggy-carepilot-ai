"""Generate the exploratory findings report from cleaned orders."""

from pathlib import Path

import pandas as pd

from src.data import markdown_table


def write_findings():
    df = pd.read_csv("data/processed/orders_clean.csv")
    columns = ["order_value_inr", "delivery_distance_km", "actual_delivery_min", "restaurant_rating"]
    summary = df[columns].describe(percentiles=[0.25, 0.5, 0.75]).loc[["min", "25%", "50%", "75%", "max"]]
    skew = df[columns].skew()
    outliers = []
    for column in columns:
        q1, q3 = df[column].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
        outliers.append({"column": column, "lower fence": low, "upper fence": high,
                         "outliers": int(((df[column] < low) | (df[column] > high)).sum())})
    corr = df.select_dtypes(include="number").corr()["refund_requested"].drop("refund_requested")
    corr = corr.reindex(corr.abs().sort_values(ascending=False).index).rename_axis("column").reset_index(name="correlation")
    report = ["# Exploratory findings", "Population: 4,000 deduplicated, imputed orders.",
              "## Five-number summaries", markdown_table(summary.rename_axis("statistic").reset_index()),
              f"The most skewed column by absolute sample skewness is {skew.abs().idxmax()} ({skew[skew.abs().idxmax()]:.4f}). Its long tail makes the distribution asymmetric.",
              "## 1.5 × IQR outliers", markdown_table(pd.DataFrame(outliers)),
              "## Numeric correlations with refund_requested", markdown_table(corr)]
    for column in ["city_tier", "payment_mode", "weather"]:
        rates = df.groupby(column, observed=True)["refund_requested"].agg(orders="size", refunds="sum", refund_rate="mean").reset_index()
        rates["refund_percent"] = rates.pop("refund_rate") * 100
        report.extend([f"## Refund rate by {column}", markdown_table(rates)])
    Path("docs/eda_findings.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_findings()
