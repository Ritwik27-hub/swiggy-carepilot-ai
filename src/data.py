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


def write_audit():
    """Write the raw-data audit to docs/data_audit.md from the repository root."""
    from pathlib import Path

    df = read_orders("data/raw/orders.csv")
    audit = audit_orders(df)
    columns = pd.DataFrame({"column": audit["dtypes"].index,
                            "dtype": audit["dtypes"].values,
                            "missing": audit["missing"].values})
    summary = audit["describe"].rename_axis("statistic").reset_index()
    report = ["# Data audit", f"Raw shape: {audit['shape'][0]} rows, {audit['shape'][1]} columns.",
              f"Exact duplicate rows beyond first occurrences: {audit['duplicates']}.",
              "## Column types and missing values", markdown_table(columns),
              "## Numeric summary", markdown_table(summary),
              "## Cleaning decisions", "To be added with the cleaning implementation."]
    Path("docs/data_audit.md").write_text("\n\n".join(report) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_audit()
