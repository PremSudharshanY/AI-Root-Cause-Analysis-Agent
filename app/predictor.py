"""
AI ROOT CAUSE ANALYSIS AGENT
SMART BUSINESS PREDICTION ENGINE

Classifies business metrics as:

1. CALCULATED
2. ML-PREDICTABLE
3. NOT PREDICTABLE

The engine:
- detects deterministic business formulas
- prevents target leakage
- excludes IDs
- excludes downstream/calculated metrics
- trains ExtraTrees only when appropriate
- returns results compatible with analyzer.py
"""

from __future__ import annotations

import re
import sys
from typing import Any

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# COLUMN ALIASES
# ============================================================

ALIASES = {
    "profit": [
        "profit",
        "net_profit",
        "gross_profit",
        "profit_amount",
        "profit_loss",
        "profitloss",
        "net_income",
        "earnings",
    ],

    "revenue": [
        "revenue",
        "sales",
        "sales_amount",
        "total_sales",
        "gross_sales",
        "turnover",
        "total_revenue",
        "total_price",
        "order_value",
        "transaction_value",
        "total_amount",
        "amount",
    ],

    "quantity": [
        "quantity",
        "qty",
        "units",
        "order_quantity",
        "item_quantity",
    ],

    "price": [
        "selling_price",
        "sale_price",
        "unit_price",
        "price",
        "sellingprice",
        "unitprice",
    ],

    "cost": [
        "cost",
        "cost_price",
        "unit_cost",
        "purchase_price",
        "buying_price",
        "total_cost",
        "cost_amount",
    ],

    "discount": [
        "discount",
        "discount_pct",
        "discount_percent",
        "discount_percentage",
        "discount_rate",
    ],

    "delivery_time": [
        "delivery_time",
        "delivery_time_mins",
        "delivery_minutes",
        "delivery_time_minutes",
        "shipping_time",
        "delivery_duration",
    ],
}


# ============================================================
# NORMALIZATION
# ============================================================

def normalize_column(column: str) -> str:
    value = str(column).strip().lower()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    value = re.sub(r"_+", "_", value)
    return value.strip("_")


def role_for_column(column: str) -> str | None:
    normalized = normalize_column(column)

    for role, aliases in ALIASES.items():
        for alias in aliases:
            if normalized == normalize_column(alias):
                return role

    return None


def find_column(
    df: pd.DataFrame,
    role: str,
) -> str | None:

    for column in df.columns:
        if role_for_column(column) == role:
            return column

    return None


def numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


# ============================================================
# FORMULA VALIDATION
# ============================================================

def compare_formula(
    actual: pd.Series,
    calculated: pd.Series,
) -> dict[str, Any]:

    actual = numeric(actual)
    calculated = numeric(calculated)

    mask = (
        actual.notna()
        & calculated.notna()
        & np.isfinite(actual)
        & np.isfinite(calculated)
    )

    if mask.sum() < 30:
        return {
            "match_ratio": 0.0,
            "median_error": float("inf"),
            "mean_error": float("inf"),
        }

    a = actual.loc[mask].astype(float)
    c = calculated.loc[mask].astype(float)

    denominator = np.maximum(np.abs(a), 1.0)

    relative_error = np.abs(a - c) / denominator

    return {
        "match_ratio": float(
            (relative_error <= 0.01).mean()
        ),
        "median_error": float(
            np.median(relative_error)
        ),
        "mean_error": float(
            np.mean(relative_error)
        ),
    }


# ============================================================
# REVENUE FORMULA
# ============================================================

def discover_revenue_formula(
    df: pd.DataFrame,
    revenue_column: str,
) -> dict[str, Any] | None:

    quantity = find_column(df, "quantity")
    price = find_column(df, "price")
    discount = find_column(df, "discount")

    if not quantity or not price:
        return None

    q = numeric(df[quantity])
    p = numeric(df[price])

    candidates = [
        (
            f"{quantity} × {price}",
            q * p,
        )
    ]

    if discount:

        d = numeric(df[discount])

        candidates.append(
            (
                f"{quantity} × {price} × (1 - {discount})",
                q * p * (1 - d),
            )
        )

        candidates.append(
            (
                f"{quantity} × {price} × (1 - {discount}/100)",
                q * p * (1 - d / 100),
            )
        )

    best = None

    for formula, calculated in candidates:

        result = compare_formula(
            df[revenue_column],
            calculated,
        )

        if (
            best is None
            or result["match_ratio"]
            > best["validation"]["match_ratio"]
        ):
            best = {
                "formula": formula,
                "validation": result,
            }

    if (
        best
        and best["validation"]["match_ratio"] >= 0.95
    ):
        return best

    return None


# ============================================================
# PROFIT FORMULA
# ============================================================

def discover_profit_formula(
    df: pd.DataFrame,
    profit_column: str,
) -> dict[str, Any] | None:

    revenue = find_column(df, "revenue")
    quantity = find_column(df, "quantity")
    cost = find_column(df, "cost")
    price = find_column(df, "price")
    discount = find_column(df, "discount")

    candidates = []

    if revenue and quantity and cost:

        r = numeric(df[revenue])
        q = numeric(df[quantity])
        c = numeric(df[cost])

        candidates.append(
            (
                f"{revenue} - ({quantity} × {cost})",
                r - (q * c),
            )
        )

    if quantity and price and cost:

        q = numeric(df[quantity])
        p = numeric(df[price])
        c = numeric(df[cost])

        candidates.append(
            (
                f"{quantity} × ({price} - {cost})",
                q * (p - c),
            )
        )

    if (
        quantity
        and price
        and cost
        and discount
    ):

        q = numeric(df[quantity])
        p = numeric(df[price])
        c = numeric(df[cost])
        d = numeric(df[discount])

        candidates.append(
            (
                f"{quantity} × {price} × (1 - {discount}) "
                f"- ({quantity} × {cost})",
                q * p * (1 - d) - q * c,
            )
        )

        candidates.append(
            (
                f"{quantity} × {price} × (1 - {discount}/100) "
                f"- ({quantity} × {cost})",
                q * p * (1 - d / 100) - q * c,
            )
        )

    if revenue and cost:

        r = numeric(df[revenue])
        c = numeric(df[cost])

        candidates.append(
            (
                f"{revenue} - {cost}",
                r - c,
            )
        )

    best = None

    for formula, calculated in candidates:

        result = compare_formula(
            df[profit_column],
            calculated,
        )

        if (
            best is None
            or result["match_ratio"]
            > best["validation"]["match_ratio"]
        ):
            best = {
                "formula": formula,
                "validation": result,
            }

    if (
        best
        and best["validation"]["match_ratio"] >= 0.95
    ):
        return best

    return None


# ============================================================
# FORMULA DISCOVERY
# ============================================================

def discover_formula(
    df: pd.DataFrame,
    target: str,
    role: str | None,
):

    if role == "revenue":
        return discover_revenue_formula(
            df,
            target,
        )

    if role == "profit":
        return discover_profit_formula(
            df,
            target,
        )

    return None


# ============================================================
# ID DETECTION
# ============================================================

def is_id_like(
    series: pd.Series,
    column: str,
) -> bool:

    name = normalize_column(column)

    if (
        name.endswith("_id")
        or name.startswith("id_")
    ):
        return True

    if name in {
        "id",
        "uuid",
        "guid",
        "email",
        "phone",
        "mobile",
    }:
        return True

    if (
        pd.api.types.is_object_dtype(series)
        or pd.api.types.is_string_dtype(series)
    ):

        ratio = (
            series.nunique(dropna=True)
            / max(len(series), 1)
        )

        if ratio > 0.95:
            return True

    return False


# ============================================================
# LEAKAGE PROTECTION
# ============================================================

def excluded_columns(
    df: pd.DataFrame,
    target: str,
    role: str | None,
    calculated_roles: set[str] | None = None,
) -> list[str]:

    calculated_roles = calculated_roles or set()

    excluded = {target}

    # --------------------------------------------------------
    # IDs
    # --------------------------------------------------------

    for column in df.columns:

        if column == target:
            continue

        if is_id_like(
            df[column],
            column,
        ):
            excluded.add(column)

    # --------------------------------------------------------
    # Known business relationships
    # --------------------------------------------------------

    for column in df.columns:

        if column == target:
            continue

        column_role = role_for_column(column)
        name = normalize_column(column)

        # Never use calculated metrics as ML inputs.
        if column_role in calculated_roles:
            excluded.add(column)

        # Profit prediction:
        # Revenue and Profit are downstream.
        if role == "profit":

            if (
                column_role in {
                    "profit",
                    "revenue",
                }
                or "margin" in name
            ):
                excluded.add(column)

        # Revenue prediction:
        # Revenue and Profit are downstream.
        elif role == "revenue":

            if (
                column_role in {
                    "revenue",
                    "profit",
                }
                or "margin" in name
            ):
                excluded.add(column)

        # Quantity prediction:
        # Revenue and Profit are downstream.
        elif role == "quantity":

            if (
                column_role in {
                    "quantity",
                    "revenue",
                    "profit",
                }
                or "total_price" in name
            ):
                excluded.add(column)

        # Discount prediction:
        # Profit and Revenue contain discount mathematically.
        elif role == "discount":

            if column_role in {
                "discount",
                "revenue",
                "profit",
            }:
                excluded.add(column)

        # Price prediction:
        # Don't allow Revenue/Profit because they contain price.
        elif role == "price":

            if column_role in {
                "price",
                "revenue",
                "profit",
            }:
                excluded.add(column)

        # Cost prediction:
        # Don't allow Profit/Revenue.
        elif role == "cost":

            if column_role in {
                "cost",
                "profit",
                "revenue",
            }:
                excluded.add(column)

        # Delivery prediction:
        elif role == "delivery_time":

            if column_role == "delivery_time":
                excluded.add(column)

    return sorted(excluded)


# ============================================================
# FEATURE SELECTION
# ============================================================

def select_features(
    df: pd.DataFrame,
    target: str,
    role: str | None,
    calculated_roles: set[str] | None = None,
):

    excluded = excluded_columns(
        df,
        target,
        role,
        calculated_roles,
    )

    features = []
    numeric_features = []
    categorical_features = []

    for column in df.columns:

        if column in excluded:
            continue

        if pd.api.types.is_datetime64_any_dtype(
            df[column]
        ):
            continue

        converted = numeric(
            df[column]
        )

        numeric_ratio = (
            converted.notna().mean()
        )

        if numeric_ratio >= 0.80:

            if converted.nunique(
                dropna=True
            ) > 1:

                features.append(column)
                numeric_features.append(column)

            continue

        if (
            pd.api.types.is_object_dtype(df[column])
            or pd.api.types.is_string_dtype(df[column])
            or pd.api.types.is_bool_dtype(df[column])
        ):

            unique = df[column].nunique(
                dropna=True
            )

            if 2 <= unique <= 50:

                features.append(column)
                categorical_features.append(column)

    return (
        features,
        numeric_features,
        categorical_features,
        excluded,
    )


# ============================================================
# TRAIN MODEL
# ============================================================

def train_model(
    df: pd.DataFrame,
    target: str,
    role: str | None,
    calculated_roles: set[str] | None = None,
) -> dict[str, Any]:

    result = {
        "status": "failed",
        "target_column": target,
        "classification": "NOT PREDICTABLE",
        "reason": None,
    }

    try:

        y = numeric(
            df[target]
        )

        mask = y.notna()

        y = y.loc[mask]

        working = df.loc[
            mask
        ].copy()

        if len(y) < 100:

            result["reason"] = (
                "Not enough valid observations."
            )

            return result

        (
            features,
            numeric_features,
            categorical_features,
            excluded,
        ) = select_features(
            working,
            target,
            role,
            calculated_roles,
        )

        if not features:

            result["reason"] = (
                "No independent predictor columns available."
            )

            return result

        X = working[
            features
        ].copy()

        for column in numeric_features:

            X[column] = numeric(
                X[column]
            )

        for column in categorical_features:

            X[column] = (
                X[column]
                .astype("string")
                .fillna("Missing")
            )

        transformers = []

        if numeric_features:

            transformers.append(
                (
                    "numeric",

                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="median"
                                ),
                            )
                        ]
                    ),

                    numeric_features,
                )
            )

        if categorical_features:

            transformers.append(
                (
                    "categorical",

                    Pipeline(
                        [
                            (
                                "imputer",
                                SimpleImputer(
                                    strategy="most_frequent"
                                ),
                            ),

                            (
                                "encoder",
                                OneHotEncoder(
                                    handle_unknown="ignore",
                                    sparse_output=False,
                                ),
                            ),
                        ]
                    ),

                    categorical_features,
                )
            )

        processor = ColumnTransformer(
            transformers=transformers
        )

        model = ExtraTreesRegressor(
            n_estimators=250,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1,
        )

        pipeline = Pipeline(
            [
                (
                    "preprocessor",
                    processor,
                ),
                (
                    "model",
                    model,
                ),
            ]
        )

        (
            X_train,
            X_test,
            y_train,
            y_test,
        ) = train_test_split(
            X,
            y,
            test_size=0.20,
            random_state=42,
        )

        pipeline.fit(
            X_train,
            y_train,
        )

        predictions = pipeline.predict(
            X_test
        )

        r2 = float(
            r2_score(
                y_test,
                predictions,
            )
        )

        mae = float(
            mean_absolute_error(
                y_test,
                predictions,
            )
        )

        rmse = float(
            np.sqrt(
                mean_squared_error(
                    y_test,
                    predictions,
                )
            )
        )

        # ----------------------------------------------------
        # Classification
        # ----------------------------------------------------

        if r2 < 0.20:

            classification = "NOT PREDICTABLE"
            quality = "Poor"

            reason = (
                "Available independent columns do not "
                "provide enough predictive power."
            )

        elif r2 >= 0.80:

            classification = "ML-PREDICTABLE"
            quality = "Excellent"

            reason = (
                f"Model explains approximately "
                f"{r2 * 100:.1f}% of target variation."
            )

        elif r2 >= 0.60:

            classification = "ML-PREDICTABLE"
            quality = "Good"

            reason = (
                f"Model explains approximately "
                f"{r2 * 100:.1f}% of target variation."
            )

        elif r2 >= 0.40:

            classification = "ML-PREDICTABLE"
            quality = "Moderate"

            reason = (
                f"Model has moderate predictive power "
                f"(R²={r2:.3f})."
            )

        else:

            classification = "NOT PREDICTABLE"
            quality = "Weak"

            reason = (
                f"Model has insufficient predictive power "
                f"(R²={r2:.3f})."
            )

        # ----------------------------------------------------
        # Feature importance
        # ----------------------------------------------------

        importance = []

        try:

            names = (
                pipeline
                .named_steps[
                    "preprocessor"
                ]
                .get_feature_names_out()
            )

            values = (
                pipeline
                .named_steps[
                    "model"
                ]
                .feature_importances_
            )

            importance_df = pd.DataFrame(
                {
                    "feature": names,
                    "importance": values,
                }
            )

            importance_df = (
                importance_df
                .sort_values(
                    "importance",
                    ascending=False,
                )
                .head(20)
            )

            importance = (
                importance_df
                .to_dict(
                    orient="records"
                )
            )

        except Exception:
            pass

        result.update(
            {
                "status": "trained",
                "classification": classification,
                "quality": quality,
                "reason": reason,
                "model": pipeline,
                "rows_used": len(y),
                "features": features,
                "numeric_features": numeric_features,
                "categorical_features": categorical_features,
                "excluded_columns": excluded,
                "metrics": {
                    "r2": r2,
                    "mae": mae,
                    "rmse": rmse,
                },
                "feature_importance": importance,
            }
        )

        return result

    except Exception as exc:

        result["reason"] = (
            f"{type(exc).__name__}: {exc}"
        )

        return result


# ============================================================
# COMPLETE ENGINE
# ============================================================

def build_prediction_suite(
    df: pd.DataFrame,
    detected: dict[str, list[str]] | None = None,
) -> dict[str, Any]:

    targets = []

    # --------------------------------------------------------
    # Detect business targets
    # --------------------------------------------------------

    seen = set()

    for column in df.columns:

        role = role_for_column(
            column
        )

        if role is None:
            continue

        if role in seen:
            continue

        converted = numeric(
            df[column]
        )

        if converted.notna().sum() < 50:
            continue

        if converted.nunique(dropna=True) < 2:
            continue

        seen.add(role)

        formula = discover_formula(
            df,
            column,
            role,
        )

        targets.append(
            {
                "role": role,
                "column": column,
                "classification": (
                    "CALCULATED"
                    if formula
                    else "PENDING"
                ),
                "formula": (
                    formula["formula"]
                    if formula
                    else None
                ),
                "formula_validation": (
                    formula["validation"]
                    if formula
                    else None
                ),
            }
        )

    # --------------------------------------------------------
    # Calculated roles
    # --------------------------------------------------------

    calculated_roles = {
        target["role"]
        for target in targets
        if target["classification"] == "CALCULATED"
    }

    # --------------------------------------------------------
    # Train models
    # --------------------------------------------------------

    models = {}

    for target in targets:

        role = target["role"]
        column = target["column"]

        if (
            target["classification"]
            == "CALCULATED"
        ):

            validation = target[
                "formula_validation"
            ]

            models[role] = {
                "status": "calculated",
                "classification": "CALCULATED",
                "target_column": column,
                "formula": target["formula"],
                "reason": (
                    f"Formula matches "
                    f"{validation['match_ratio'] * 100:.1f}% "
                    f"of rows within 1% tolerance."
                ),
                "metrics": None,
                "feature_importance": [],
                "features": [],
                "excluded_columns": [],
            }

        else:

            model_result = train_model(
                df,
                column,
                role,
                calculated_roles,
            )

            models[role] = model_result

            target["classification"] = (
                model_result["classification"]
            )

            target["quality"] = (
                model_result.get("quality")
            )

            target["reason"] = (
                model_result.get("reason")
            )

    return {
        "targets_detected": targets,
        "models": models,
    }


# ============================================================
# PUBLIC API
# ============================================================

def predict_dataset(
    df: pd.DataFrame,
) -> dict[str, Any]:

    return build_prediction_suite(df)


# ============================================================
# COMMAND LINE
# ============================================================

def main():

    if len(sys.argv) < 2:

        print(
            "Usage:"
        )

        print(
            "python app/predictor.py "
            "data/raw/orders.csv"
        )

        sys.exit(1)

    path = sys.argv[1]

    print("=" * 70)
    print(
        "AI ROOT CAUSE ANALYSIS AGENT"
    )
    print(
        "LEAKAGE-SAFE FORMULA-AWARE "
        "PREDICTION ENGINE"
    )
    print("=" * 70)

    df = pd.read_csv(
        path,
        low_memory=False,
    )

    print()
    print(
        f"Dataset: {path}"
    )

    print(
        f"Rows   : {len(df):,}"
    )

    print(
        f"Columns: {len(df.columns):,}"
    )

    suite = build_prediction_suite(
        df
    )

    print()
    print("=" * 70)
    print(
        "TARGET CLASSIFICATION"
    )
    print("=" * 70)

    for target in suite[
        "targets_detected"
    ]:

        print()
        print(
            target["role"].upper()
        )

        print(
            f"Column         : "
            f"{target['column']}"
        )

        print(
            f"Classification : "
            f"{target['classification']}"
        )

        if target.get("formula"):

            print(
                f"Formula        : "
                f"{target['formula']}"
            )

            validation = target[
                "formula_validation"
            ]

            print(
                f"Formula Match  : "
                f"{validation['match_ratio'] * 100:.2f}%"
            )

        elif target.get("reason"):

            print(
                f"Reason         : "
                f"{target['reason']}"
            )

    print()
    print("=" * 70)
    print(
        "MODEL RESULTS"
    )
    print("=" * 70)

    for role, result in suite[
        "models"
    ].items():

        print()
        print(
            f"TARGET: {role.upper()}"
        )

        print(
            f"Column         : "
            f"{result.get('target_column')}"
        )

        print(
            f"Classification : "
            f"{result.get('classification')}"
        )

        if (
            result.get("classification")
            == "CALCULATED"
        ):

            print(
                f"Formula        : "
                f"{result.get('formula')}"
            )

            print(
                f"Evidence       : "
                f"{result.get('reason')}"
            )

            continue

        if result.get("status") != "trained":

            print(
                f"Reason         : "
                f"{result.get('reason')}"
            )

            continue

        metrics = result.get(
            "metrics",
            {},
        )

        print(
            f"R²             : "
            f"{metrics.get('r2', 0):.4f}"
        )

        print(
            f"MAE            : "
            f"{metrics.get('mae', 0):,.4f}"
        )

        print(
            f"RMSE           : "
            f"{metrics.get('rmse', 0):,.4f}"
        )

        print(
            f"Quality        : "
            f"{result.get('quality')}"
        )

        print()
        print(
            "Features Used:"
        )

        for feature in result.get(
            "features",
            [],
        ):

            print(
                f"  + {feature}"
            )

        print()
        print(
            "Excluded / Leakage-Protected:"
        )

        for column in result.get(
            "excluded_columns",
            [],
        ):

            print(
                f"  - {column}"
            )

        print()
        print(
            "Top Drivers:"
        )

        for item in result.get(
            "feature_importance",
            [],
        )[:10]:

            print(
                f"  "
                f"{item['feature']:<50}"
                f"{item['importance']:.4f}"
            )

    print()
    print("=" * 70)
    print(
        "PREDICTION ENGINE COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()