from pathlib import Path
import pandas as pd


# ============================================================
# AI ROOT CAUSE ANALYSIS AGENT
# REPORTING MODULE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

REPORT_DIR = PROJECT_ROOT / "outputs" / "reports"
CHART_DIR = PROJECT_ROOT / "outputs" / "charts"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
CHART_DIR.mkdir(parents=True, exist_ok=True)


def load_reports():
    """
    Load the root-cause engine outputs.
    """

    root_cause_file = REPORT_DIR / "root_cause_analysis.csv"
    recommendation_file = REPORT_DIR / "recommendations.csv"

    if not root_cause_file.exists():
        raise FileNotFoundError(
            f"Missing file: {root_cause_file}\n"
            "Run root_cause_engine.py first."
        )

    if not recommendation_file.exists():
        raise FileNotFoundError(
            f"Missing file: {recommendation_file}\n"
            "Run root_cause_engine.py first."
        )

    root_causes = pd.read_csv(root_cause_file)
    recommendations = pd.read_csv(recommendation_file)

    return root_causes, recommendations


def generate_summary(root_causes, recommendations):
    """
    Generate a human-readable root cause summary.
    """

    print("\n")
    print("=" * 70)
    print("AI ROOT CAUSE ANALYSIS REPORT")
    print("=" * 70)

    print("\nTOP ROOT CAUSES")
    print("-" * 70)

    for _, row in root_causes.iterrows():

        rank = row.get("rank", "")
        cause = row.get("root_cause", "")
        confidence = row.get("confidence", "")
        evidence = row.get("evidence", "")

        print(f"\n#{rank} {cause}")
        print(f"Confidence : {confidence}")
        print(f"Evidence   : {evidence}")

    print("\n")
    print("=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)

    for _, row in recommendations.iterrows():

        priority = row.get("priority", "")
        action = row.get("action", "")
        reason = row.get("reason", "")

        print(f"\n{priority}. {action}")
        print(f"   Reason: {reason}")


def save_executive_summary(root_causes, recommendations):
    """
    Save a concise executive summary as CSV.
    """

    summary_rows = []

    for _, row in root_causes.iterrows():

        summary_rows.append({
            "Section": "Root Cause",
            "Rank": row.get("rank"),
            "Title": row.get("root_cause"),
            "Confidence": row.get("confidence"),
            "Details": row.get("evidence")
        })

    for _, row in recommendations.iterrows():

        summary_rows.append({
            "Section": "Recommendation",
            "Rank": row.get("priority"),
            "Title": row.get("action"),
            "Confidence": "",
            "Details": row.get("reason")
        })

    summary = pd.DataFrame(summary_rows)

    output_file = REPORT_DIR / "executive_summary.csv"

    summary.to_csv(output_file, index=False)

    print(f"\nExecutive summary saved:")
    print(output_file)


def save_markdown_report(root_causes, recommendations):
    """
    Generate a Markdown business report.
    """

    output_file = REPORT_DIR / "root_cause_report.md"

    lines = []

    lines.append("# AI Root Cause Analysis Report\n")

    lines.append("## Executive Summary\n")

    if len(root_causes) > 0:

        top = root_causes.iloc[0]

        lines.append(
            f"The primary identified root cause is **{top['root_cause']}** "
            f"with **{top['confidence']}** confidence."
        )

        lines.append("")
        lines.append(f"**Evidence:** {top['evidence']}")
        lines.append("")

    lines.append("## Root Causes\n")

    for _, row in root_causes.iterrows():

        lines.append(
            f"### {int(row['rank'])}. {row['root_cause']}"
        )

        lines.append(
            f"- **Confidence:** {row['confidence']}"
        )

        lines.append(
            f"- **Evidence:** {row['evidence']}"
        )

        lines.append("")

    lines.append("## Recommendations\n")

    for _, row in recommendations.iterrows():

        lines.append(
            f"### {int(row['priority'])}. {row['action']}"
        )

        lines.append(
            f"{row['reason']}"
        )

        lines.append("")

    with open(output_file, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    print(f"Markdown report saved:")
    print(output_file)


def main():

    print("=" * 70)
    print("AI ROOT CAUSE ANALYSIS AGENT")
    print("REPORTING MODULE")
    print("=" * 70)

    root_causes, recommendations = load_reports()

    print("\nReports loaded successfully.")

    print(f"Root causes       : {len(root_causes)}")
    print(f"Recommendations   : {len(recommendations)}")

    generate_summary(root_causes, recommendations)

    save_executive_summary(
        root_causes,
        recommendations
    )

    save_markdown_report(
        root_causes,
        recommendations
    )

    print("\n")
    print("=" * 70)
    print("REPORTING COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()