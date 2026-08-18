
"""
Generic CSV analyzer for the AI Root Cause Analysis Agent.

This version is schema-aware and deliberately conservative:
- recognizes common business column aliases
- treats total_price/order_value as revenue
- treats discount_pct/discount_percent as discount
- never invents profit when no profit/cost data exists
- detects suspicious discount scales
- returns the raw DataFrame for visualization
- prepares chart data and prediction context
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

try:
    from .predictor import build_prediction_suite
except ImportError:
    from predictor import build_prediction_suite


COLUMN_ALIASES = {
    "revenue": [
        "revenue", "sales", "sales_amount", "total_sales", "gross_sales",
        "turnover", "total_price", "order_value", "transaction_value",
        "sales_value", "amount", "total_amount"
    ],
    "profit": [
        "profit", "net_profit", "profit_amount", "gross_profit",
        "earnings", "profit_loss", "profitloss", "net_income"
    ],
    "cost": [
        "cost", "cost_price", "unit_cost", "total_cost", "purchase_cost",
        "cogs", "cost_amount"
    ],
    "quantity": ["quantity", "qty", "units", "order_quantity", "item_quantity"],
    "price": [
        "selling_price", "sale_price", "unit_price", "price",
        "sellingprice", "unitprice"
    ],
    "discount": [
        "discount", "discount_pct", "discount_percent",
        "discount_percentage", "discount_rate"
    ],
    "order": [
        "order_id", "orderid", "transaction_id", "transactionid",
        "invoice_id", "invoiceid", "order_number", "transaction_number"
    ],
    "customer": ["customer_id", "customerid", "user_id", "client_id"],
    "product": ["product_id", "productid", "sku", "item_id"],
    "category": [
        "category", "product_category", "segment", "department",
        "type", "cuisine", "item_category"
    ],
    "date": [
        "date", "order_date", "transaction_date", "invoice_date",
        "created_at", "timestamp", "datetime", "order_datetime"
    ],
    "status": [
        "order_status", "status", "delivery_status",
        "transaction_status", "payment_status"
    ],
    "delivery_time": [
        "delivery_time_mins", "delivery_time", "shipping_time",
        "delivery_minutes", "delivery_duration", "delivery_time_minutes"
    ],
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def _find_columns(df: pd.DataFrame) -> dict[str, list[str]]:
    normalized = {_norm(c): c for c in df.columns}
    result: dict[str, list[str]] = {}

    for role, aliases in COLUMN_ALIASES.items():
        aliases_n = [_norm(a) for a in aliases]
        matches = []

        for alias in aliases_n:
            if alias in normalized:
                matches.append(normalized[alias])

        # Conservative fuzzy matching.
        if not matches:
            for n, original in normalized.items():
                for alias in aliases_n:
                    if len(alias) >= 6 and (n.endswith("_" + alias) or n.startswith(alias + "_")):
                        matches.append(original)
                        break

        result[role] = list(dict.fromkeys(matches))

    return result


def _coerce_dates(df: pd.DataFrame) -> list[str]:
    date_cols = []

    for c in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[c]):
            date_cols.append(c)
            continue

        n = _norm(c)
        if any(k in n for k in ["date", "timestamp", "datetime"]):
            converted = pd.to_datetime(df[c], errors="coerce")
            if converted.notna().mean() >= 0.70:
                df[c] = converted
                date_cols.append(c)

    return date_cols


def _choose(df: pd.DataFrame, detected: dict[str, list[str]], role: str) -> str | None:
    cols = detected.get(role, [])
    return cols[0] if cols else None


def _money(x: float) -> float:
    return float(round(float(x), 2))


def _safe_records(df: pd.DataFrame, n: int = 300) -> list[dict[str, Any]]:
    sample = df.head(n).copy()

    for c in sample.columns:
        if pd.api.types.is_datetime64_any_dtype(sample[c]):
            sample[c] = sample[c].astype(str)

    sample = sample.replace({np.nan: None, np.inf: None, -np.inf: None})
    return sample.to_dict(orient="records")


def _numeric_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []

    for c in df.select_dtypes(include=np.number).columns:
        s = pd.to_numeric(df[c], errors="coerce").dropna()

        if s.empty:
            continue

        q1, q3 = s.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers = int(
            ((s < q1 - 1.5 * iqr) | (s > q3 + 1.5 * iqr)).sum()
        ) if iqr > 0 else 0

        rows.append({
            "column": c,
            "count": int(s.size),
            "mean": float(s.mean()),
            "median": float(s.median()),
            "min": float(s.min()),
            "max": float(s.max()),
            "outliers": outliers,
            "outlier_pct": float(outliers / len(s) * 100),
        })

    return pd.DataFrame(rows)


def _discount_info(df: pd.DataFrame, discount_col: str | None) -> dict[str, Any]:
    if not discount_col:
        return {
            "available": False,
            "valid": False,
            "column": None,
            "scale": None,
            "average_percent": None,
            "max_percent": None,
            "warning": None,
        }

    s = pd.to_numeric(df[discount_col], errors="coerce").dropna()

    if s.empty:
        return {
            "available": True,
            "valid": False,
            "column": discount_col,
            "scale": None,
            "average_percent": None,
            "max_percent": None,
            "warning": "Discount column contains no numeric values.",
        }

    mx = float(s.max())
    mn = float(s.min())

    if mn < 0:
        return {
            "available": True,
            "valid": False,
            "column": discount_col,
            "scale": "invalid",
            "average_percent": None,
            "max_percent": None,
            "warning": f"{discount_col} contains negative discount values.",
        }

    # 0–1 is a fraction; 0–100 is percentage points.
    if mx <= 1:
        avg_pct = float(s.mean() * 100)
        max_pct = float(mx * 100)
        scale = "fraction_0_to_1"
        valid = True
        warning = None
    elif mx <= 100:
        avg_pct = float(s.mean())
        max_pct = mx
        scale = "percent_0_to_100"
        valid = True
        warning = None
    else:
        # Do NOT silently call 157 a 157% discount.
        avg_pct = None
        max_pct = mx
        scale = "suspicious"
        valid = False
        warning = (
            f"{discount_col} contains values above 100 (maximum {mx:,.2f}). "
            "The dashboard will not interpret these values as valid percentages."
        )

    return {
        "available": True,
        "valid": valid,
        "column": discount_col,
        "scale": scale,
        "average_percent": _money(avg_pct) if avg_pct is not None else None,
        "max_percent": _money(max_pct),
        "warning": warning,
    }


def _calculate_revenue_if_needed(
    df: pd.DataFrame,
    detected: dict[str, list[str]],
) -> tuple[float | None, str | None, str | None]:
    """
    Returns revenue value, source label, and explanation.

    Priority:
      1. explicit revenue/total_price/order_value
      2. quantity * unit_price
    """
    revenue_col = _choose(df, detected, "revenue")
    qty_col = _choose(df, detected, "quantity")
    price_col = _choose(df, detected, "price")

    if revenue_col:
        value = pd.to_numeric(df[revenue_col], errors="coerce").sum(min_count=1)
        if pd.notna(value):
            return _money(value), revenue_col, None

    if qty_col and price_col:
        qty = pd.to_numeric(df[qty_col], errors="coerce")
        price = pd.to_numeric(df[price_col], errors="coerce")
        value = (qty * price).sum(min_count=1)
        if pd.notna(value):
            return _money(value), f"{qty_col} × {price_col}", (
                "Revenue was derived as quantity × unit price because no explicit revenue column was found."
            )

    return None, None, None


def _root_causes(df: pd.DataFrame, detected: dict[str, list[str]]):
    causes = []
    recs = []

    profit_col = _choose(df, detected, "profit")
    discount_col = _choose(df, detected, "discount")
    quantity_col = _choose(df, detected, "quantity")
    delivery_col = _choose(df, detected, "delivery_time")
    cost_col = _choose(df, detected, "cost")
    price_col = _choose(df, detected, "price")

    if profit_col:
        p = pd.to_numeric(df[profit_col], errors="coerce")
        valid_p = p.dropna()
        neg = valid_p[valid_p < 0]

        if len(neg):
            causes.append({
                "root_cause": "Negative profitability",
                "evidence": (
                    f"{len(neg):,} rows ({len(neg) / len(valid_p) * 100:.2f}%) "
                    f"have negative {profit_col}, creating a combined loss of "
                    f"₹{_money(neg.sum()):,.2f}."
                ),
                "severity": "High",
                "impact": _money(neg.sum()),
            })

            recs.append({
                "priority": 1,
                "action": "Investigate the products, customers, or transactions generating negative profit.",
                "reason": "Negative-profit records directly reduce total profitability.",
            })

    discount = _discount_info(df, discount_col)

    if discount_col and profit_col:
        d = pd.to_numeric(df[discount_col], errors="coerce")
        p = pd.to_numeric(df[profit_col], errors="coerce")
        valid = pd.DataFrame({"discount": d, "profit": p}).dropna()

        # Only compare discount levels when the scale is trustworthy.
        if discount["valid"] and len(valid) >= 20 and valid["discount"].nunique() >= 2:
            if discount["scale"] == "fraction_0_to_1":
                threshold = 0.10
            else:
                threshold = 10.0

            low = valid[valid["discount"] < threshold]["profit"]
            high = valid[valid["discount"] >= threshold]["profit"]

            if len(low) and len(high):
                diff = float(low.mean() - high.mean())

                causes.append({
                    "root_cause": "Discounting associated with lower profitability",
                    "evidence": (
                        f"Average profit below 10% discount is ₹{_money(low.mean()):,.2f}, "
                        f"versus ₹{_money(high.mean()):,.2f} at/above 10%; "
                        f"gap ₹{_money(diff):,.2f} per row."
                    ),
                    "severity": "High" if diff > 0 else "Medium",
                    "impact": _money(diff),
                })

                recs.append({
                    "priority": 2,
                    "action": "Review discount levels and introduce product/category-level discount limits.",
                    "reason": "Higher-discount observations show weaker average profit in this dataset.",
                })

    if cost_col and price_col:
        c = pd.to_numeric(df[cost_col], errors="coerce")
        s = pd.to_numeric(df[price_col], errors="coerce")
        margin = (
            (s - c) / s.replace(0, np.nan) * 100
        ).replace([np.inf, -np.inf], np.nan).dropna()

        if len(margin):
            causes.append({
                "root_cause": "Thin pricing margin",
                "evidence": (
                    f"Average gross margin from {price_col} and {cost_col} "
                    f"is {_money(margin.mean()):.2f}%."
                ),
                "severity": "High" if margin.mean() < 10 else "Medium",
                "impact": _money(margin.mean()),
            })

            recs.append({
                "priority": 3,
                "action": "Review pricing and cost structure for low-margin products.",
                "reason": "Thin gross margin leaves little room for discounts and operating costs.",
            })

    if quantity_col:
        q = pd.to_numeric(df[quantity_col], errors="coerce").dropna()

        if len(q) >= 20:
            q1, q3 = q.quantile([0.25, 0.75])
            iqr = q3 - q1

            if iqr > 0:
                pct = float(
                    ((q < q1 - 1.5 * iqr) | (q > q3 + 1.5 * iqr)).mean() * 100
                )

                if pct >= 3:
                    causes.append({
                        "root_cause": f"Significant outliers in {quantity_col}",
                        "evidence": f"{pct:.2f}% of values in {quantity_col} are statistical outliers.",
                        "severity": "Medium",
                        "impact": pct,
                    })

                    recs.append({
                        "priority": 4,
                        "action": f"Investigate extreme observations in {quantity_col}.",
                        "reason": "Outliers may represent unusual demand, bulk orders, or data-quality issues.",
                    })

    if delivery_col:
        t = pd.to_numeric(df[delivery_col], errors="coerce").dropna()

        if len(t) >= 20:
            q1, q3 = t.quantile([.25, .75])
            iqr = q3 - q1

            if iqr > 0:
                pct = float(
                    ((t < q1 - 1.5 * iqr) | (t > q3 + 1.5 * iqr)).mean() * 100
                )

                if pct >= 5:
                    causes.append({
                        "root_cause": "Delivery-time variability",
                        "evidence": f"{pct:.2f}% of {delivery_col} values are statistical outliers.",
                        "severity": "Medium",
                        "impact": pct,
                    })

                    recs.append({
                        "priority": 5,
                        "action": "Investigate extreme delivery times and late-delivery segments.",
                        "reason": "Delivery outliers can indicate operational bottlenecks and service failures.",
                    })

    if discount.get("warning"):
        recs.append({
            "priority": 6,
            "action": "Validate the discount column before making discount decisions.",
            "reason": discount["warning"],
        })

    if not causes:
        causes.append({
            "root_cause": "No strong automated root cause detected",
            "evidence": "The dataset does not contain enough recognizable business measures for the current rule set.",
            "severity": "Low",
            "impact": 0,
        })

    severity_order = {"High": 0, "Medium": 1, "Low": 2}
    root_df = pd.DataFrame(causes)
    root_df["_severity_order"] = root_df["severity"].map(severity_order).fillna(9)
    root_df = (
        root_df.sort_values(["_severity_order", "impact"], ascending=[True, False])
        .drop(columns="_severity_order")
        .reset_index(drop=True)
    )
    root_df.insert(0, "rank", range(1, len(root_df) + 1))

    rec_df = pd.DataFrame(recs)
    if not rec_df.empty:
        rec_df = rec_df.sort_values("priority").drop_duplicates("action").reset_index(drop=True)

    return root_df, rec_df


def _charts(df: pd.DataFrame, detected: dict[str, list[str]]) -> dict[str, Any]:
    charts = {}

    # Revenue/profit by date if a valid date exists.
    date_col = _choose(df, detected, "date")
    revenue_col = _choose(df, detected, "revenue")
    profit_col = _choose(df, detected, "profit")

    if date_col:
        temp = pd.DataFrame({"date": pd.to_datetime(df[date_col], errors="coerce")}).dropna()

        if not temp.empty:
            if revenue_col:
                temp["revenue"] = pd.to_numeric(df.loc[temp.index, revenue_col], errors="coerce")
                daily = temp.groupby("date", as_index=False)["revenue"].sum()
                charts["revenue_trend"] = daily.to_dict(orient="list")

            if profit_col:
                temp["profit"] = pd.to_numeric(df.loc[temp.index, profit_col], errors="coerce")
                daily = temp.groupby("date", as_index=False)["profit"].sum()
                charts["profit_trend"] = daily.to_dict(orient="list")

    # Profit by discount.
    if profit_col and detected.get("discount"):
        discount_col = detected["discount"][0]
        d = pd.to_numeric(df[discount_col], errors="coerce")
        p = pd.to_numeric(df[profit_col], errors="coerce")

        temp = pd.DataFrame({"discount": d, "profit": p}).dropna()
        info = _discount_info(df, discount_col)

        if info["valid"] and not temp.empty:
            if info["scale"] == "fraction_0_to_1":
                temp["discount_pct"] = temp["discount"] * 100
            else:
                temp["discount_pct"] = temp["discount"]

            grp = (
                temp.groupby("discount_pct", as_index=False)["profit"]
                .mean()
                .sort_values("discount_pct")
            )

            charts["profit_by_discount"] = {
                "type": "line",
                "title": "Average Profit by Discount",
                "labels": grp["discount_pct"].round(2).tolist(),
                "values": grp["profit"].round(2).tolist(),
            }

    return charts


def analyze_csv(csv_path: str | Path) -> dict[str, Any]:
    csv_path = Path(csv_path)

    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    df = pd.read_csv(csv_path, low_memory=False)

    original_columns = list(df.columns)
    date_columns = _coerce_dates(df)
    detected = _find_columns(df)

    numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
    categorical_cols = df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    revenue_value, revenue_source, revenue_note = _calculate_revenue_if_needed(df, detected)

    profit_col = _choose(df, detected, "profit")
    cost_col = _choose(df, detected, "cost")
    qty_col = _choose(df, detected, "quantity")
    discount_col = _choose(df, detected, "discount")

    kpis = {
        "revenue": revenue_value,
        "revenue_source": revenue_source,
        "revenue_note": revenue_note,
        "profit": None,
        "profit_source": None,
        "profit_available": False,
        "profit_margin": None,
        "orders": int(len(df)),
        "unique_orders": None,
        "average_discount": None,
        "max_discount": None,
        "discount_valid": False,
        "discount_warning": None,
        "quantity": None,
        "cost": None,
    }

    order_col = _choose(df, detected, "order")
    if order_col:
        kpis["unique_orders"] = int(df[order_col].nunique(dropna=True))

    if profit_col:
        p = pd.to_numeric(df[profit_col], errors="coerce")
        p_sum = p.sum(min_count=1)

        if pd.notna(p_sum):
            kpis["profit"] = _money(p_sum)
            kpis["profit_source"] = profit_col
            kpis["profit_available"] = True

    if kpis["profit_available"] and revenue_value not in (None, 0):
        kpis["profit_margin"] = _money(kpis["profit"] / revenue_value * 100)

    discount_info = _discount_info(df, discount_col)

    kpis["average_discount"] = discount_info["average_percent"]
    kpis["max_discount"] = discount_info["max_percent"]
    kpis["discount_valid"] = discount_info["valid"]
    kpis["discount_warning"] = discount_info["warning"]

    if qty_col:
        kpis["quantity"] = _money(
            pd.to_numeric(df[qty_col], errors="coerce").sum(min_count=1)
        )

    if cost_col:
        kpis["cost"] = _money(
            pd.to_numeric(df[cost_col], errors="coerce").sum(min_count=1)
        )

    root_causes, recommendations = _root_causes(df, detected)

    profile = {
        "rows": int(len(df)),
        "columns": int(len(df.columns)),
        "numeric_columns": numeric_cols,
        "categorical_columns": categorical_cols,
        "datetime_columns": date_columns,
        "duplicate_rows": int(df.duplicated().sum()),
        "missing_values": {
            c: int(v) for c, v in df.isna().sum().items() if v > 0
        },
        "column_types": {c: str(t) for c, t in df.dtypes.items()},
    }

    predictions = build_prediction_suite(df, detected)

    context = {
        "dataset": csv_path.name,
        "profile": profile,
        "detected_columns": detected,
        "kpis": kpis,
        "root_causes": root_causes.to_dict(orient="records"),
        "recommendations": recommendations.to_dict(orient="records"),
        "predictions": predictions.get("summary", {}),
    }

    return {
        "data": df,
        "profile": profile,
        "detected_columns": detected,
        "kpis": kpis,
        "root_causes": root_causes,
        "recommendations": recommendations,
        "numeric_summary": _numeric_summary(df),
        "charts": _charts(df, detected),
        "predictions": predictions,
        "chatbot_context": context,
        "preview": _safe_records(df, 300),
        "source_file": str(csv_path),
        "columns": original_columns,
        "discount_info": discount_info,
    }
