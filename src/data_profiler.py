"""
Generic CSV data profiler for the AI Root Cause Analysis Agent.

Purpose:
- Accept an arbitrary CSV
- Inspect schema, types, missing values, duplicates
- Detect likely business columns using flexible keyword matching
- Produce a structured profile that later modules can consume

This module does NOT assume the dataset is Zepto-specific.
"""

from pathlib import Path
import json
import re
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "reports"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# Flexible business vocabulary.
# The profiler chooses columns by name first, then falls back to numeric columns.
METRIC_ALIASES = {
    "revenue": [
        "revenue", "sales", "sale_amount", "sales_amount",
        "turnover", "gmv", "total_sales", "income"
    ],
    "profit": [
        "profit", "net_profit", "gross_profit", "earnings",
        "contribution", "margin_value"
    ],
    "cost": [
        "cost", "cost_price", "unit_cost", "purchase_cost",
        "expense", "expenses", "cogs"
    ],
    "price": [
        "selling_price", "sale_price", "unit_price", "price",
        "amount", "order_value", "aov"
    ],
    "orders": [
        "orders", "order_count", "transactions", "transaction_count",
        "purchases", "sales_count"
    ],
    "quantity": [
        "quantity", "qty", "units", "volume"
    ],
    "discount": [
        "discount", "discount_rate", "discount_pct", "discount_percent",
        "markdown", "promotion"
    ],
    "return": [
        "return", "returned", "return_rate", "refund", "refund_rate"
    ],
    "cancel": [
        "cancel", "cancelled", "canceled", "cancellation",
        "cancellation_rate"
    ],
}


def normalize_column_name(name):
    """Convert a column name into a comparable form."""
    value = str(name).strip().lower()
    value = re.sub(r"[%₹$]", "", value)
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def find_metric_columns(df):
    """
    Detect likely business metrics from column names.

    Returns:
        dict such as {"revenue": "Total_Revenue", "profit": "Profit"}
    """
    normalized = {
        column: normalize_column_name(column)
        for column in df.columns
    }

    detected = {}

    for metric, aliases in METRIC_ALIASES.items():
        aliases_normalized = [normalize_column_name(x) for x in aliases]

        # Exact match first.
        for original, normalized_name in normalized.items():
            if normalized_name in aliases_normalized:
                detected[metric] = original
                break

        # Then substring match.
        if metric not in detected:
            for original, normalized_name in normalized.items():
                if any(alias in normalized_name for alias in aliases_normalized):
                    detected[metric] = original
                    break

    return detected


def profile_dataset(csv_path):
    """
    Profile any CSV and return a structured dictionary.
    """

    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path)

    numeric_columns = df.select_dtypes(include="number").columns.tolist()
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)

    metric_columns = find_metric_columns(df)

    column_profile = []

    for column in df.columns:
        series = df[column]

        item = {
            "column": column,
            "dtype": str(series.dtype),
            "missing": int(series.isna().sum()),
            "missing_pct": round(float(series.isna().mean() * 100), 2),
            "unique_values": int(series.nunique(dropna=True)),
        }

        if pd.api.types.is_numeric_dtype(series):
            item["min"] = float(series.min()) if not series.dropna().empty else None
            item["max"] = float(series.max()) if not series.dropna().empty else None
            item["mean"] = float(series.mean()) if not series.dropna().empty else None

        column_profile.append(item)

    profile = {
        "file": str(csv_path),
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "missing_value_columns": missing.index.tolist(),
        "metric_columns": metric_columns,
        "column_profile": column_profile,
    }

    return df, profile


def save_profile(profile):
    """Save the profile as JSON for downstream modules."""
    output_file = OUTPUT_DIR / "dataset_profile.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(profile, file, indent=2, ensure_ascii=False)

    return output_file


def print_profile(profile):
    """Print a concise business-friendly profile."""

    print("\n" + "=" * 70)
    print("GENERIC DATASET PROFILE")
    print("=" * 70)

    print(f"\nDataset       : {profile['file']}")
    print(f"Rows          : {profile['rows']:,}")
    print(f"Columns       : {profile['columns']:,}")
    print(f"Duplicate rows: {profile['duplicate_rows']:,}")

    print("\nColumn types")
    print("-" * 70)
    print(f"Numeric       : {len(profile['numeric_columns'])}")
    print(f"Categorical   : {len(profile['categorical_columns'])}")

    print("\nDetected business metrics")
    print("-" * 70)

    if profile["metric_columns"]:
        for metric, column in profile["metric_columns"].items():
            print(f"{metric:<15}: {column}")
    else:
        print("No standard business metrics detected.")

    print("\nMissing values")
    print("-" * 70)

    if profile["missing_value_columns"]:
        for column in profile["missing_value_columns"]:
            details = next(
                item for item in profile["column_profile"]
                if item["column"] == column
            )
            print(
                f"{column:<30} "
                f"{details['missing']:,} "
                f"({details['missing_pct']:.2f}%)"
            )
    else:
        print("No missing values detected.")

    print("=" * 70)


def main():
    """
    Command-line usage:

        python src/data_profiler.py path/to/file.csv
    """

    import argparse

    parser = argparse.ArgumentParser(
        description="Profile an arbitrary CSV for the AI Root Cause Analysis Agent."
    )

    parser.add_argument(
        "csv_path",
        help="Path to the CSV file to analyze"
    )

    args = parser.parse_args()

    df, profile = profile_dataset(args.csv_path)

    print_profile(profile)

    output_file = save_profile(profile)

    print(f"\nProfile saved:")
    print(output_file)

    return df, profile


if __name__ == "__main__":
    main()