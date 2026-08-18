"""
AI ROOT CAUSE ANALYSIS AGENT
Interactive Streamlit Dashboard

Features:
- Upload any CSV
- Automatic profiling
- Executive KPIs
- Automatic visualizations
- Root-cause analysis
- Formula-aware prediction results
- ML feature drivers
- AI Analyst chatbot
- Exportable reports
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# ============================================================
# PATH SETUP
# ============================================================

APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent

if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from analyzer import analyze_csv
from chatbot import create_chatbot


# ============================================================
# PAGE CONFIG
# ============================================================

st.set_page_config(
    page_title="AI Root Cause Analysis Agent",
    page_icon="🔎",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
    .stApp { background: #0b1120; color: #f8fafc; }
    [data-testid="stAppViewContainer"] { background: #0b1120; }
    [data-testid="stHeader"] { background: #0b1120; }
    [data-testid="stSidebar"] { background: #111827; border-right: 1px solid #1f2937; }
    [data-testid="stSidebar"] * { color: #e5e7eb; }

    .main-header { padding: 1rem 0 0.8rem 0; }
    .main-title {
        font-size: 2.25rem; font-weight: 800; color: #f8fafc;
        margin-bottom: 0.2rem; letter-spacing: -0.02em;
    }
    .main-subtitle { color: #94a3b8; font-size: 0.95rem; margin-bottom: 1.5rem; }

    .metric-card {
        background: #111827; border-radius: 14px; padding: 18px;
        border: 1px solid #1f2937; min-height: 125px;
        box-shadow: 0 4px 18px rgba(0,0,0,0.18);
    }
    .metric-label {
        color: #94a3b8; font-size: 0.78rem; font-weight: 700;
        text-transform: uppercase; letter-spacing: 0.05em;
    }
    .metric-value { color: #f8fafc; font-size: 1.7rem; font-weight: 800; margin-top: 8px; }

    .section-title {
        font-size: 1.35rem; font-weight: 750; color: #f8fafc;
        margin-top: 1.3rem; margin-bottom: 0.8rem;
    }
    .info-box {
        background: #111827; border: 1px solid #1f2937;
        border-radius: 12px; padding: 16px; margin-bottom: 12px;
    }
    .cause-number { font-size: 1.1rem; font-weight: 800; color: #f8fafc; }
    .cause-evidence { color: #cbd5e1; margin-top: 6px; line-height: 1.55; }

    .badge-high { background: #451a1a; color: #fca5a5; padding: 4px 9px; border-radius: 20px; font-size: 0.75rem; font-weight: 700; }
    .badge-medium { background: #422006; color: #fcd34d; padding: 4px 9px; border-radius: 20px; font-size: 0.75rem; font-weight: 700; }
    .badge-calculated { background: #052e16; color: #86efac; padding: 4px 9px; border-radius: 20px; font-size: 0.75rem; font-weight: 700; }
    .badge-predictable { background: #172554; color: #93c5fd; padding: 4px 9px; border-radius: 20px; font-size: 0.75rem; font-weight: 700; }
    .badge-not-predictable { background: #451a1a; color: #fca5a5; padding: 4px 9px; border-radius: 20px; font-size: 0.75rem; font-weight: 700; }

    .stMarkdown, p, label { color: #e5e7eb; }
    [data-testid="stDataFrame"] { border: 1px solid #1f2937; border-radius: 10px; }

    input, textarea, select {
        background-color: #111827 !important;
        color: #f8fafc !important;
        border-color: #374151 !important;
    }
    [data-testid="stFileUploader"] {
        background: #111827; border: 1px solid #374151;
        border-radius: 12px; padding: 10px;
    }
    [data-testid="stExpander"] {
        background: #111827; border: 1px solid #1f2937; border-radius: 12px;
    }
    .stButton > button {
        background: #1e293b; color: #f8fafc;
        border: 1px solid #334155; border-radius: 9px; font-weight: 600;
    }
    .stButton > button:hover { border-color: #60a5fa; color: #ffffff; }
    .stDownloadButton > button {
        background: #2563eb; color: white; border: none;
        border-radius: 9px; font-weight: 700;
    }
    [data-testid="stAlert"] { background: #111827; border: 1px solid #374151; }
    [data-testid="stChatMessage"] {
        background: #111827; border: 1px solid #1f2937; border-radius: 12px;
    }
    button[data-baseweb="tab"] { color: #94a3b8 !important; }
    button[data-baseweb="tab"][aria-selected="true"] { color: #60a5fa !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPERS
# ============================================================

def format_number(value):
    if value is None:
        return "N/A"

    try:
        value = float(value)
    except Exception:
        return "N/A"

    if np.isnan(value) or np.isinf(value):
        return "N/A"

    absolute = abs(value)

    if absolute >= 1_000_000_000:
        return f"{value / 1_000_000_000:.2f}B"

    if absolute >= 1_000_000:
        return f"{value / 1_000_000:.2f}M"

    if absolute >= 1_000:
        return f"{value / 1_000:.2f}K"

    return f"{value:,.2f}"


def format_currency(value):
    if value is None:
        return "N/A"

    try:
        value = float(value)
    except Exception:
        return "N/A"

    if np.isnan(value) or np.isinf(value):
        return "N/A"

    sign = "-" if value < 0 else ""
    value = abs(value)

    if value >= 1_000_000_000:
        return f"{sign}₹{value / 1_000_000_000:.2f}B"

    if value >= 1_000_000:
        return f"{sign}₹{value / 1_000_000:.2f}M"

    if value >= 1_000:
        return f"{sign}₹{value / 1_000:.2f}K"

    return f"{sign}₹{value:,.2f}"


def format_percent(value):
    if value is None:
        return "N/A"

    try:
        return f"{float(value):.2f}%"
    except Exception:
        return "N/A"


def find_role_column(df, role):
    aliases = {
        "revenue": [
            "revenue",
            "sales",
            "sales_amount",
            "total_sales",
            "total_revenue",
            "total_price",
            "amount",
        ],
        "profit": [
            "profit",
            "net_profit",
            "gross_profit",
            "profit_loss",
        ],
        "quantity": [
            "quantity",
            "qty",
            "units",
        ],
        "discount": [
            "discount",
            "discount_pct",
            "discount_percent",
            "discount_percentage",
        ],
        "price": [
            "selling_price",
            "sale_price",
            "unit_price",
            "price",
        ],
        "cost": [
            "cost",
            "cost_price",
            "unit_cost",
            "purchase_price",
        ],
    }

    normalized = {}

    for column in df.columns:
        key = (
            str(column)
            .strip()
            .lower()
            .replace(" ", "_")
            .replace("-", "_")
        )
        normalized[key] = column

    for alias in aliases.get(role, []):
        key = alias.lower().replace("-", "_")

        if key in normalized:
            return normalized[key]

    return None


def extract_kpi(
    result,
    df,
    role,
    default=None,
):
    kpis = result.get("kpis", {})

    if role in kpis:
        return kpis[role]

    column = find_role_column(df, role)

    if column and column in df.columns:
        return pd.to_numeric(
            df[column],
            errors="coerce",
        ).sum()

    return default


def get_root_causes(result):
    causes = result.get("root_causes")

    if causes is None:
        return pd.DataFrame()

    if isinstance(causes, pd.DataFrame):
        return causes.copy()

    try:
        return pd.DataFrame(causes)
    except Exception:
        return pd.DataFrame()


def get_recommendations(result):
    recommendations = result.get(
        "recommendations"
    )

    if recommendations is None:
        return pd.DataFrame()

    if isinstance(
        recommendations,
        pd.DataFrame,
    ):
        return recommendations.copy()

    try:
        return pd.DataFrame(
            recommendations
        )
    except Exception:
        return pd.DataFrame()


def safe_numeric_columns(df):
    return list(
        df.select_dtypes(
            include=["number"]
        ).columns
    )


def safe_categorical_columns(df):
    return list(
        df.select_dtypes(
            include=["object", "string", "category", "bool"]
        ).columns
    )


# ============================================================
# VISUALIZATION FUNCTIONS
# ============================================================

def render_numeric_visualizations(df):
    numeric_cols = safe_numeric_columns(df)

    if not numeric_cols:
        st.info(
            "No numeric columns were detected for numeric visualizations."
        )
        return

    st.markdown(
        '<div class="section-title">📊 Numeric Analysis</div>',
        unsafe_allow_html=True,
    )

    selected = st.selectbox(
        "Choose a numeric column",
        numeric_cols,
        key="numeric_chart_column",
    )

    series = pd.to_numeric(
        df[selected],
        errors="coerce",
    ).dropna()

    if series.empty:
        st.warning(
            f"No valid numeric values found in `{selected}`."
        )
        return

    col1, col2 = st.columns(2)

    with col1:
        hist_df = pd.DataFrame(
            {selected: series}
        )

        fig = px.histogram(
            hist_df,
            x=selected,
            nbins=40,
            title=f"Distribution of {selected}",
        )

        fig.update_layout(
            template="plotly_dark",
            height=400,
        )

        st.plotly_chart(
            fig,
            width="stretch",
        )

    with col2:
        box_df = pd.DataFrame(
            {selected: series}
        )

        fig = px.box(
            box_df,
            y=selected,
            title=f"Outlier Analysis — {selected}",
        )

        fig.update_layout(
            template="plotly_dark",
            height=400,
        )

        st.plotly_chart(
            fig,
            width="stretch",
        )


def render_categorical_visualizations(df):
    categorical_cols = (
        safe_categorical_columns(df)
    )

    if not categorical_cols:
        return

    st.markdown(
        '<div class="section-title">🏷️ Category Analysis</div>',
        unsafe_allow_html=True,
    )

    usable = []

    for column in categorical_cols:

        unique = df[column].nunique(
            dropna=True
        )

        if 2 <= unique <= 30:
            usable.append(column)

    if not usable:
        st.info(
            "No suitable categorical columns were found."
        )
        return

    selected = st.selectbox(
        "Choose a categorical column",
        usable,
        key="category_chart_column",
    )

    counts = (
        df[selected]
        .fillna("Missing")
        .astype(str)
        .value_counts()
        .head(15)
        .reset_index()
    )

    counts.columns = [
        selected,
        "Count",
    ]

    fig = px.bar(
        counts,
        x="Count",
        y=selected,
        orientation="h",
        title=f"Top Categories — {selected}",
    )

    fig.update_layout(
        template="plotly_dark",
        height=450,
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )


def render_correlation(df):
    numeric_cols = safe_numeric_columns(df)

    if len(numeric_cols) < 2:
        return

    st.markdown(
        '<div class="section-title">🔗 Correlation Analysis</div>',
        unsafe_allow_html=True,
    )

    # Avoid huge correlation matrices.
    selected = numeric_cols[:30]

    corr = (
        df[selected]
        .corr(numeric_only=True)
    )

    fig = px.imshow(
        corr,
        text_auto=".2f",
        aspect="auto",
        title="Numeric Correlation Matrix",
    )

    fig.update_layout(
        template="plotly_dark",
        height=650,
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )


def render_relationship_chart(df):
    numeric_cols = safe_numeric_columns(df)

    if len(numeric_cols) < 2:
        return

    st.markdown(
        '<div class="section-title">📈 Relationship Analysis</div>',
        unsafe_allow_html=True,
    )

    x_col = st.selectbox(
        "X-axis",
        numeric_cols,
        key="relationship_x",
    )

    remaining = [
        c for c in numeric_cols
        if c != x_col
    ]

    if not remaining:
        return

    y_col = st.selectbox(
        "Y-axis",
        remaining,
        key="relationship_y",
    )

    sample = df[
        [x_col, y_col]
    ].copy()

    sample[x_col] = pd.to_numeric(
        sample[x_col],
        errors="coerce",
    )

    sample[y_col] = pd.to_numeric(
        sample[y_col],
        errors="coerce",
    )

    sample = sample.dropna()

    if len(sample) > 10_000:
        sample = sample.sample(
            10_000,
            random_state=42,
        )

    fig = px.scatter(
        sample,
        x=x_col,
        y=y_col,
        opacity=0.55,
        title=f"{y_col} vs {x_col}",
    )

    fig.update_layout(
        template="plotly_dark",
        height=500,
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )


def render_time_series(df):
    date_cols = []

    for column in df.columns:

        converted = pd.to_datetime(
            df[column],
            errors="coerce",
        )

        if (
            converted.notna().mean()
            >= 0.70
        ):
            date_cols.append(
                column
            )

    if not date_cols:
        return

    numeric_cols = safe_numeric_columns(df)

    if not numeric_cols:
        return

    st.markdown(
        '<div class="section-title">📅 Time Analysis</div>',
        unsafe_allow_html=True,
    )

    date_col = st.selectbox(
        "Date column",
        date_cols,
        key="time_date_column",
    )

    metric = st.selectbox(
        "Metric",
        numeric_cols,
        key="time_metric_column",
    )

    temp = pd.DataFrame()

    temp["date"] = pd.to_datetime(
        df[date_col],
        errors="coerce",
    )

    temp["value"] = pd.to_numeric(
        df[metric],
        errors="coerce",
    )

    temp = temp.dropna()

    if temp.empty:
        return

    temp = (
        temp
        .groupby(
            pd.Grouper(
                key="date",
                freq="D",
            )
        )["value"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        temp,
        x="date",
        y="value",
        markers=True,
        title=f"{metric} Over Time",
    )

    fig.update_layout(
        template="plotly_dark",
        height=450,
    )

    st.plotly_chart(
        fig,
        width="stretch",
    )


# ============================================================
# ROOT CAUSE SECTION
# ============================================================

def render_root_causes(result):

    causes = get_root_causes(
        result
    )

    if causes.empty:

        st.info(
            "No root causes were detected."
        )

        return

    st.markdown(
        '<div class="section-title">🔎 Root Cause Analysis</div>',
        unsafe_allow_html=True,
    )

    for index, row in causes.iterrows():

        root_cause = row.get(
            "root_cause",
            row.get(
                "Root Cause",
                "Unknown",
            ),
        )

        evidence = row.get(
            "evidence",
            row.get(
                "Evidence",
                "No evidence available.",
            ),
        )

        severity = row.get(
            "severity",
            row.get(
                "Severity",
                "Medium",
            ),
        )

        if str(severity).lower() == "high":
            badge = "badge-high"
        else:
            badge = "badge-medium"

        st.markdown(
            f"""
            <div class="info-box">

            <div>
                <span class="cause-number">
                    #{index + 1} {root_cause}
                </span>

                <span class="{badge}" style="float:right;">
                    {severity}
                </span>
            </div>

            <div class="cause-evidence">
                {evidence}
            </div>

            </div>
            """,
            unsafe_allow_html=True,
        )

    # Root cause impact chart
    if (
        "impact" in causes.columns
        and pd.to_numeric(
            causes["impact"],
            errors="coerce",
        ).notna().any()
    ):

        chart_df = causes.copy()

        chart_df["impact"] = pd.to_numeric(
            chart_df["impact"],
            errors="coerce",
        )

        chart_df = chart_df.dropna(
            subset=["impact"]
        )

        if not chart_df.empty:

            fig = px.bar(
                chart_df,
                x="impact",
                y="root_cause",
                orientation="h",
                title="Estimated Root-Cause Impact",
            )

            fig.update_layout(
                template="plotly_dark",
                height=400,
            )

            st.plotly_chart(
                fig,
                width="stretch",
            )


# ============================================================
# PREDICTION SECTION
# ============================================================

def render_predictions(result):

    prediction_data = result.get(
        "predictions",
        {},
    )

    targets = prediction_data.get(
        "targets_detected",
        [],
    )

    models = prediction_data.get(
        "models",
        {},
    )

    st.markdown(
        '<div class="section-title">🤖 Smart Prediction Center</div>',
        unsafe_allow_html=True,
    )

    if not targets:

        st.info(
            "No business prediction targets were detected in this dataset."
        )

        return

    calculated = [
        x for x in targets
        if x.get("classification")
        == "CALCULATED"
    ]

    predictable = [
        x for x in targets
        if x.get("classification")
        == "ML-PREDICTABLE"
    ]

    not_predictable = [
        x for x in targets
        if x.get("classification")
        == "NOT PREDICTABLE"
    ]

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Calculated",
            len(calculated),
        )

    with c2:
        st.metric(
            "ML-Predictable",
            len(predictable),
        )

    with c3:
        st.metric(
            "Not Predictable",
            len(not_predictable),
        )

    rows = []

    for target in targets:

        role = target.get(
            "role",
            "",
        )

        model = models.get(
            role,
            {},
        )

        metrics = model.get(
            "metrics",
            {},
        ) or {}

        classification = target.get(
            "classification",
            "UNKNOWN",
        )

        rows.append(
            {
                "Metric": target.get(
                    "column",
                    role,
                ),
                "Type": classification,
                "Quality": target.get(
                    "quality",
                    model.get(
                        "quality",
                        "—",
                    ),
                ),
                "R²": metrics.get(
                    "r2",
                    "—",
                ),
                "MAE": metrics.get(
                    "mae",
                    "—",
                ),
                "RMSE": metrics.get(
                    "rmse",
                    "—",
                ),
                "Formula": target.get(
                    "formula",
                    "—",
                ),
            }
        )

    table = pd.DataFrame(rows)

    st.dataframe(
        table,
        width="stretch",
        hide_index=True,
    )

    # Detailed cards
    for target in targets:

        role = target.get(
            "role",
            "",
        )

        column = target.get(
            "column",
            role,
        )

        classification = target.get(
            "classification",
            "UNKNOWN",
        )

        model = models.get(
            role,
            {},
        )

        with st.expander(
            f"{column} — {classification}"
        ):

            if classification == "CALCULATED":

                st.success(
                    f"Calculated metric detected."
                )

                st.write(
                    f"**Formula:** "
                    f"{target.get('formula', 'N/A')}"
                )

                validation = target.get(
                    "formula_validation"
                )

                if validation:

                    st.write(
                        f"**Formula match:** "
                        f"{validation.get('match_ratio', 0) * 100:.2f}%"
                    )

                continue

            metrics = model.get(
                "metrics",
                {},
            ) or {}

            m1, m2, m3 = st.columns(3)

            with m1:
                st.metric(
                    "R²",
                    f"{metrics.get('r2', 0):.4f}",
                )

            with m2:
                st.metric(
                    "MAE",
                    f"{metrics.get('mae', 0):,.4f}",
                )

            with m3:
                st.metric(
                    "RMSE",
                    f"{metrics.get('rmse', 0):,.4f}",
                )

            st.write(
                model.get(
                    "reason",
                    "No additional explanation.",
                )
            )

            importance = model.get(
                "feature_importance",
                [],
            )

            if importance:

                importance_df = pd.DataFrame(
                    importance
                )

                importance_df = (
                    importance_df
                    .sort_values(
                        "importance",
                        ascending=True,
                    )
                    .tail(10)
                )

                fig = px.bar(
                    importance_df,
                    x="importance",
                    y="feature",
                    orientation="h",
                    title=f"Top Drivers — {column}",
                )

                fig.update_layout(
                    template="plotly_dark",
                    height=400,
                )

                st.plotly_chart(
                    fig,
                    width="stretch",
                )


# ============================================================
# RECOMMENDATIONS
# ============================================================

def render_recommendations(result):

    recommendations = (
        get_recommendations(result)
    )

    if recommendations.empty:
        return

    st.markdown(
        '<div class="section-title">💡 Recommended Actions</div>',
        unsafe_allow_html=True,
    )

    for index, row in recommendations.iterrows():

        action = row.get(
            "action",
            row.get(
                "recommendation",
                row.get(
                    "Recommendation",
                    "Review finding.",
                ),
            ),
        )

        reason = row.get(
            "reason",
            row.get(
                "Reason",
                "",
            ),
        )

        st.markdown(
            f"""
            <div class="info-box">
                <b>{index + 1}. {action}</b>
                <br>
                <span style="color:#6b7280;">
                    {reason}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ============================================================
# EXPORT
# ============================================================

def create_summary_csv(result):

    causes = get_root_causes(
        result
    )

    recommendations = (
        get_recommendations(result)
    )

    output = io.StringIO()

    output.write(
        "AI ROOT CAUSE ANALYSIS REPORT\n\n"
    )

    output.write(
        "ROOT CAUSES\n"
    )

    if not causes.empty:
        causes.to_csv(
            output,
            index=False,
        )

    output.write(
        "\nRECOMMENDATIONS\n"
    )

    if not recommendations.empty:
        recommendations.to_csv(
            output,
            index=False,
        )

    return output.getvalue()


# ============================================================
# CHATBOT
# ============================================================

def render_chatbot(result):

    st.markdown(
        '<div class="section-title">🤖 AI Analyst</div>',
        unsafe_allow_html=True,
    )

    st.caption(
        "Ask questions about the uploaded dataset, KPIs, root causes, recommendations, predictions, or columns."
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    # Create chatbot
    try:

        bot = create_chatbot(
            result
        )

    except Exception as exc:

        st.error(
            f"Unable to initialize AI Analyst: {exc}"
        )

        return

    examples = [
        "What is the total revenue?",
        "What are the biggest root causes?",
        "What is causing the profit problem?",
        "Which metrics can be predicted?",
        "How are discounts affecting the business?",
        "What should management do first?",
    ]

    st.write("**Try asking:**")

    cols = st.columns(3)

    for index, question in enumerate(
        examples
    ):

        with cols[index % 3]:

            if st.button(
                question,
                key=f"example_{index}",
                width="stretch",
            ):

                st.session_state.chat_history.append(
                    {
                        "role": "user",
                        "content": question,
                    }
                )

                try:
                    answer = bot.answer(
                        question
                    )
                except Exception as exc:
                    answer = (
                        f"Unable to answer: {exc}"
                    )

                st.session_state.chat_history.append(
                    {
                        "role": "assistant",
                        "content": answer,
                    }
                )

    for message in (
        st.session_state.chat_history
    ):

        with st.chat_message(
            message["role"]
        ):

            st.markdown(
                message["content"]
            )

    question = st.chat_input(
        "Ask the AI Analyst..."
    )

    if question:

        st.session_state.chat_history.append(
            {
                "role": "user",
                "content": question,
            }
        )

        try:

            answer = bot.answer(
                question
            )

        except Exception as exc:

            answer = (
                f"I couldn't answer that question: {exc}"
            )

        st.session_state.chat_history.append(
            {
                "role": "assistant",
                "content": answer,
            }
        )

        st.rerun()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "## 🔎 AI Root Cause Agent"
    )

    st.write(
        "Upload a business CSV and let the system automatically profile, analyze, visualize and explain it."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV",
        type=["csv"],
    )

    st.divider()

    st.markdown(
        "### Analysis Pipeline"
    )

    st.write(
        "1. 📥 Upload"
    )

    st.write(
        "2. 🔍 Profile"
    )

    st.write(
        "3. 🧠 Root Cause"
    )

    st.write(
        "4. 📊 Visualize"
    )

    st.write(
        "5. 🤖 Predict"
    )

    st.write(
        "6. 💬 Ask AI"
    )


# ============================================================
# HEADER
# ============================================================

st.markdown(
    """
    <div class="main-header">
        <div class="main-title">
            🔎 AI Root Cause Analysis Agent
        </div>

    </div>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# NO DATA
# ============================================================

if uploaded_file is None:

    st.info(
        "👈 Upload a CSV from the sidebar to begin the analysis."
    )

    st.markdown(
        """
        ### What this dashboard does

        **📊 Business Analysis**
        Automatically calculates revenue, profit, margins,
        discounts, volumes and other available metrics.

        **🔎 Root Cause Analysis**
        Finds negative profitability, discount problems,
        outliers, concentration risks and other data-driven issues.

        **📈 Visual Analytics**
        Automatically creates distributions, relationships,
        correlations, category analysis and time trends.

        **🤖 Smart Prediction**
        Separates metrics into:
        - Calculated
        - ML-Predictable
        - Not Predictable

        **💬 AI Analyst**
        Ask natural-language questions about the uploaded dataset.
        """
    )

    st.stop()


# ============================================================
# LOAD DATA
# ============================================================

try:

    file_bytes = uploaded_file.getvalue()

    df = pd.read_csv(
        io.BytesIO(file_bytes),
        low_memory=False,
    )

except Exception as exc:

    st.error(
        f"Unable to read this CSV: {exc}"
    )

    st.stop()


# ============================================================
# ANALYSIS
# ============================================================

file_signature = (
    uploaded_file.name,
    len(file_bytes),
)

if (
    "analysis_signature"
    not in st.session_state
    or st.session_state.analysis_signature
    != file_signature
):

    with st.spinner(
        "🧠 Analyzing your dataset..."
    ):

        try:

            # Save temporary uploaded CSV
            temp_dir = PROJECT_ROOT / "outputs"

            temp_dir.mkdir(
                exist_ok=True
            )

            temp_path = (
                temp_dir
                / "_uploaded_analysis.csv"
            )

            temp_path.write_bytes(
                file_bytes
            )

            result = analyze_csv(
                str(temp_path)
            )

            result["raw_df"] = df.copy()

            st.session_state.analysis_result = (
                result
            )

            st.session_state.analysis_signature = (
                file_signature
            )

            st.session_state.chat_history = []

        except Exception as exc:

            st.error(
                "Analysis failed."
            )

            st.exception(
                exc
            )

            st.stop()

else:

    result = st.session_state.analysis_result


# ============================================================
# SUCCESS BANNER
# ============================================================

st.success(
    f"Analysis complete — **{uploaded_file.name}**"
)


# ============================================================
# EXECUTIVE OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-title">📊 Executive Overview</div>',
    unsafe_allow_html=True,
)

revenue = extract_kpi(
    result,
    df,
    "revenue",
)

profit = extract_kpi(
    result,
    df,
    "profit",
)

quantity = extract_kpi(
    result,
    df,
    "quantity",
)

discount_column = find_role_column(
    df,
    "discount",
)

if discount_column:

    discount_series = pd.to_numeric(
        df[discount_column],
        errors="coerce",
    )

    average_discount = (
        discount_series.mean()
    )

    # Convert decimal discount to percentage
    if (
        average_discount is not None
        and not pd.isna(average_discount)
        and average_discount <= 1.0
    ):
        average_discount *= 100

else:

    average_discount = None


profit_column = find_role_column(
    df,
    "profit",
)

if profit_column:

    profit_series = pd.to_numeric(
        df[profit_column],
        errors="coerce",
    )

    negative_profit = int(
        (profit_series < 0).sum()
    )

else:

    negative_profit = 0


if (
    revenue is not None
    and profit is not None
    and float(revenue) != 0
):

    margin = (
        float(profit)
        / float(revenue)
        * 100
    )

else:

    margin = None


c1, c2, c3, c4, c5, c6 = st.columns(6)

with c1:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                Revenue
            </div>
            <div class="metric-value">
                {format_currency(revenue)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c2:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                Profit
            </div>
            <div class="metric-value">
                {format_currency(profit)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c3:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                Profit Margin
            </div>
            <div class="metric-value">
                {format_percent(margin)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c4:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                Records
            </div>
            <div class="metric-value">
                {format_number(len(df))}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c5:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                Avg Discount
            </div>
            <div class="metric-value">
                {format_percent(average_discount)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

with c6:

    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">
                Negative Profit Rows
            </div>
            <div class="metric-value">
                {format_number(negative_profit)}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ============================================================
# DATASET PROFILE
# ============================================================

with st.expander(
    "📋 Dataset Profile",
    expanded=False,
):

    profile = result.get(
        "profile",
        {},
    )

    p1, p2, p3, p4 = st.columns(4)

    with p1:
        st.metric(
            "Rows",
            f"{len(df):,}",
        )

    with p2:
        st.metric(
            "Columns",
            f"{len(df.columns):,}",
        )

    with p3:
        st.metric(
            "Duplicate Rows",
            f"{df.duplicated().sum():,}",
        )

    with p4:
        st.metric(
            "Missing Cells",
            f"{int(df.isna().sum().sum()):,}",
        )

    st.dataframe(
        pd.DataFrame(
            {
                "Column": df.columns,
                "Data Type": [
                    str(df[c].dtype)
                    for c in df.columns
                ],
                "Missing": [
                    int(df[c].isna().sum())
                    for c in df.columns
                ],
                "Unique": [
                    int(df[c].nunique())
                    for c in df.columns
                ],
            }
        ),
        width="stretch",
        hide_index=True,
    )


# ============================================================
# ROOT CAUSES
# ============================================================

render_root_causes(
    result
)


# ============================================================
# RECOMMENDATIONS
# ============================================================

render_recommendations(
    result
)


# ============================================================
# VISUAL ANALYSIS
# ============================================================

st.markdown(
    '<div class="section-title">📈 Visual Analysis</div>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "📊 Numeric",
        "🏷️ Categories",
        "🔗 Correlation",
        "📈 Relationships",
        "📅 Time",
    ]
)

with tab1:

    render_numeric_visualizations(
        df
    )

with tab2:

    render_categorical_visualizations(
        df
    )

with tab3:

    render_correlation(
        df
    )

with tab4:

    render_relationship_chart(
        df
    )

with tab5:

    render_time_series(
        df
    )


# ============================================================
# PREDICTIONS
# ============================================================

render_predictions(
    result
)


# ============================================================
# RAW DATA
# ============================================================

with st.expander(
    "🗃️ Uploaded Data Preview",
    expanded=False,
):

    st.dataframe(
        df.head(100),
        width="stretch",
        height=450,
    )


# ============================================================
# AI CHATBOT
# ============================================================

st.divider()

render_chatbot(
    result
)


# ============================================================
# EXPORT
# ============================================================

st.divider()

st.markdown(
    '<div class="section-title">📥 Export</div>',
    unsafe_allow_html=True,
)

summary_csv = create_summary_csv(
    result
)

st.download_button(
    label="📥 Download Analysis Report",
    data=summary_csv,
    file_name="ai_root_cause_analysis.csv",
    mime="text/csv",
    width="stretch",
)