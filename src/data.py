"""Read, audit and clean the generated care datasets."""

import pandas as pd


def read_orders(path):
    """Read the orders CSV without changing the raw file."""
    return pd.read_csv(path)


def read_tickets(path):
    """Read the tickets CSV without changing the raw file."""
    return pd.read_csv(path)


def audit_orders(df):
    """Return the shape, types, missing counts, duplicates and numeric summary."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "duplicates": int(df.duplicated().sum()),
        "describe": df.describe(include="number"),
    }


def markdown_table(frame):
    """Format a small DataFrame as a Markdown table without extra packages."""
    def cell(value):
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|")

    rows = [list(frame.columns)] + frame.values.tolist()
    lines = ["| " + " | ".join(map(cell, rows[0])) + " |"]
    lines.append("| " + " | ".join(["---"] * len(rows[0])) + " |")
    lines.extend("| " + " | ".join(map(cell, row)) + " |" for row in rows[1:])
    return "\n".join(lines)


def clean_orders(df):
    """Deduplicate, parse dates, fill missing values and flag high-value orders."""
    clean = df.drop_duplicates(keep="first").copy()
    clean["order_date"] = pd.to_datetime(clean["order_date"], format="%d-%m-%Y", errors="raise")
    clean["restaurant_rating"] = clean["restaurant_rating"].fillna(clean["restaurant_rating"].median())
    clean["customer_age"] = clean["customer_age"].fillna(clean["customer_age"].median())
    q1, q3 = clean["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    clean["is_high_value"] = (clean["order_value_inr"] < q1 - 1.5 * iqr) | (clean["order_value_inr"] > q3 + 1.5 * iqr)
    return clean.reset_index(drop=True)


def write_audit():
    """Write the raw-data audit to docs/data_audit.md from the repository root."""
    from pathlib import Path

    df = read_orders("data/raw/orders.csv")
    audit = audit_orders(df)
    columns = pd.DataFrame({"column": audit["dtypes"].index,
                            "dtype": audit["dtypes"].values,
                            "missing": audit["missing"].values})
    summary = audit["describe"].rename_axis("statistic").reset_index()
    clean = clean_orders(df)
    q1, q3 = clean["order_value_inr"].quantile([0.25, 0.75])
    report = ["# Data audit", f"Raw shape: {audit['shape'][0]} rows, {audit['shape'][1]} columns.",
              f"Exact duplicate rows beyond first occurrences: {audit['duplicates']}.",
              "## Column types and missing values", markdown_table(columns),
              "## Numeric summary", markdown_table(summary),
              "## Cleaning decisions",
              "Exact duplicates are removed, keeping the first occurrence. Dates are parsed using DD-MM-YYYY.",
              f"Missing restaurant ratings and ages are filled with their respective medians ({clean['restaurant_rating'].median():.1f} and {clean['customer_age'].median():.1f}). The median is robust to extreme values and preserves the typical rating and age.",
              f"The IQR rule flags {int(clean['is_high_value'].sum())} orders outside {q1 - 1.5 * (q3 - q1):.2f} to {q3 + 1.5 * (q3 - q1):.2f} INR. Flagged orders are retained because genuine large orders can be valuable and deleting them would change the population. The flag can also include ordinary orders above the statistical cutoff.",
              "Cleaning statistics use all rows as specified in the brief. This can leak information from the test split. In production, fit imputation and flag thresholds on training data only.",
              "## Feature choices",
              "Distance bands use (-infinity, 3], (3, 7], (7, 10] and (10, infinity) km. Open-ended outer bands cover every observed distance.",
              "Membership uses Basic = 0, Silver = 1 and Gold = 2. Alphabetical encoding would put Gold before Silver. That would misrepresent the increasing membership levels.",
              "Nominal categories are one-hot encoded. Scaling is deferred to the modelling pipeline so that its parameters are fitted on training data only. Cleaning and segmentation still use all rows as a simplification of this exercise."]
    clean.to_csv("data/processed/orders_clean.csv", index=False)
    Path("docs/data_audit.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_audit()
