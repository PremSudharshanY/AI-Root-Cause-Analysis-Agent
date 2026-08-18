"""
AI ROOT CAUSE ANALYSIS AGENT
Root Cause Engine

Purpose:
    Combine customer, product, anomaly, and experiment results
    into ranked root causes and recommended actions.
"""

from pathlib import Path
import pandas as pd


class RootCauseEngine:

    def __init__(self, processed_dir, output_dir):

        self.processed_dir = Path(processed_dir)
        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        self.customer_analysis = None
        self.product_summary = None
        self.loss_products = None
        self.high_discount = None
        self.discount_impact = None

        self.root_causes = []

    # =========================================================
    # LOAD DATA
    # =========================================================

    def load_data(self):
        """Load previously generated analysis outputs."""

        print()
        print("=" * 70)
        print("LOADING ROOT CAUSE DATA")
        print("=" * 70)

        self.customer_analysis = pd.read_csv(
            self.processed_dir / "customer_analysis.csv"
        )

        self.product_summary = pd.read_csv(
            self.processed_dir / "product_root_cause_summary.csv"
        )

        self.loss_products = pd.read_csv(
            self.processed_dir / "loss_making_products.csv"
        )

        self.high_discount = pd.read_csv(
            self.processed_dir / "product_high_discount_impact.csv"
        )

        self.discount_impact = pd.read_csv(
            self.processed_dir / "product_discount_impact.csv"
        )

        # -----------------------------------------------------
        # Print actual columns so debugging is easy
        # -----------------------------------------------------

        print()
        print("Loaded datasets:")
        print(
            f"customer_analysis        : "
            f"{self.customer_analysis.shape}"
        )
        print(
            f"product_summary          : "
            f"{self.product_summary.shape}"
        )
        print(
            f"loss_products            : "
            f"{self.loss_products.shape}"
        )
        print(
            f"high_discount            : "
            f"{self.high_discount.shape}"
        )
        print(
            f"discount_impact          : "
            f"{self.discount_impact.shape}"
        )

        print()
        print(
            "High-discount dataset columns:"
        )
        print(
            list(self.high_discount.columns)
        )

        print()
        print("Root cause datasets loaded successfully.")

    # =========================================================
    # PRODUCT LOSS ANALYSIS
    # =========================================================

    def analyze_product_losses(self):
        """Identify whether product losses are concentrated."""

        if self.loss_products is None:
            raise ValueError(
                "Loss-making product data has not been loaded."
            )

        required = [
            "Total_Profit",
            "Total_Revenue",
            "Profit_Margin"
        ]

        missing = [
            col
            for col in required
            if col not in self.loss_products.columns
        ]

        if missing:
            raise ValueError(
                "loss_making_products.csv is missing columns: "
                f"{missing}\n"
                f"Available columns: "
                f"{list(self.loss_products.columns)}"
            )

        loss_count = len(self.loss_products)

        total_loss = pd.to_numeric(
            self.loss_products["Total_Profit"],
            errors="coerce"
        ).sum()

        total_revenue = pd.to_numeric(
            self.loss_products["Total_Revenue"],
            errors="coerce"
        ).sum()

        avg_margin = pd.to_numeric(
            self.loss_products["Profit_Margin"],
            errors="coerce"
        ).mean()

        result = {
            "root_cause": "Low-margin loss-making products",

            "evidence": (
                f"{loss_count} products are loss-making, "
                f"generating ₹{total_revenue:,.2f} revenue "
                f"while producing ₹{total_loss:,.2f} "
                f"profit/loss."
            ),

            "severity": abs(total_loss),

            "confidence": "High",
        }

        self.root_causes.append(result)

    # =========================================================
    # DISCOUNT IMPACT ANALYSIS
    # =========================================================

    def analyze_discount_impact(self):
        """Determine whether discounts are associated with losses."""

        if self.discount_impact is None:
            raise ValueError(
                "Discount impact data has not been loaded."
            )

        discount = self.discount_impact.copy()

        required = [
            "Discount",
            "Profit"
        ]

        missing = [
            col
            for col in required
            if col not in discount.columns
        ]

        if missing:
            raise ValueError(
                "product_discount_impact.csv is missing columns: "
                f"{missing}\n"
                f"Available columns: "
                f"{list(discount.columns)}"
            )

        discount["Discount"] = pd.to_numeric(
            discount["Discount"],
            errors="coerce"
        )

        discount["Profit"] = pd.to_numeric(
            discount["Profit"],
            errors="coerce"
        )

        # Below 10%
        low_discount = discount[
            discount["Discount"] < 0.10
        ]

        # 10% and above
        high_discount = discount[
            discount["Discount"] >= 0.10
        ]

        low_profit = low_discount["Profit"].sum()

        high_profit = high_discount["Profit"].sum()

        result = {
            "root_cause": "Excessive discounting",

            "evidence": (
                f"Orders below 10% discount generated "
                f"₹{low_profit:,.2f} profit, while orders "
                f"at 10%+ discount generated "
                f"₹{high_profit:,.2f} profit/loss."
            ),

            "severity": abs(high_profit),

            "confidence": "High",
        }

        self.root_causes.append(result)

    # =========================================================
    # HIGH DISCOUNT EXPOSURE
    # =========================================================

    def analyze_discount_exposure(self):
        """
        Measure exposure to high-discount orders among loss-making products.

        product_high_discount_impact.csv contains:
            Product_ID
            High_Discount_Orders
            High_Discount_Revenue
            High_Discount_Profit
            Avg_Profit_Per_Order
            High_Discount_Profit_Margin

        It does NOT contain Total_Orders.

        Total_Orders is therefore taken from loss_making_products.csv,
        which contains the five loss-making products and their total
        order counts.
        """

        if self.high_discount is None:
            raise ValueError(
                "High-discount data has not been loaded."
            )

        if self.loss_products is None:
            raise ValueError(
                "Loss-making product data has not been loaded."
            )

        high_discount = self.high_discount.copy()
        loss_products = self.loss_products.copy()

        # -----------------------------------------------------
        # Validate high-discount dataset
        # -----------------------------------------------------

        required_high_discount = [
            "Product_ID",
            "High_Discount_Orders"
        ]

        missing_high_discount = [
            col
            for col in required_high_discount
            if col not in high_discount.columns
        ]

        if missing_high_discount:
            raise ValueError(
                "product_high_discount_impact.csv is missing "
                f"columns: {missing_high_discount}\n"
                f"Available columns: {list(high_discount.columns)}"
            )

        # -----------------------------------------------------
        # Validate loss-making product dataset
        # -----------------------------------------------------

        if "Total_Orders" not in loss_products.columns:
            raise ValueError(
                "loss_making_products.csv is missing "
                "'Total_Orders'.\n"
                f"Available columns: {list(loss_products.columns)}"
            )

        # -----------------------------------------------------
        # Convert values to numeric
        # -----------------------------------------------------

        loss_products["Total_Orders"] = pd.to_numeric(
            loss_products["Total_Orders"],
            errors="coerce"
        )

        high_discount["High_Discount_Orders"] = pd.to_numeric(
            high_discount["High_Discount_Orders"],
            errors="coerce"
        )

        # -----------------------------------------------------
        # Calculate totals
        # -----------------------------------------------------

        total_orders = loss_products["Total_Orders"].sum()

        high_discount_orders = (
            high_discount["High_Discount_Orders"].sum()
        )

        # -----------------------------------------------------
        # Calculate high-discount exposure
        # -----------------------------------------------------

        if total_orders > 0:
            exposure = (
                high_discount_orders
                / total_orders
            ) * 100
        else:
            exposure = 0.0

        # -----------------------------------------------------
        # Add root cause
        # -----------------------------------------------------

        result = {
            "root_cause": (
                "High exposure to discounted orders"
            ),

            "evidence": (
                f"{int(high_discount_orders):,} of "
                f"{int(total_orders):,} orders for "
                f"loss-making products are high-discount "
                f"orders ({exposure:.2f}%)."
            ),

            "severity": exposure,

            "confidence": "High",
        }

        self.root_causes.append(result)

        # -----------------------------------------------------
        # Console output
        # -----------------------------------------------------

        print()
        print("-" * 70)
        print("HIGH-DISCOUNT EXPOSURE ANALYSIS")
        print("-" * 70)
        print(
            f"High-discount orders : "
            f"{int(high_discount_orders):,}"
        )
        print(
            f"Total orders        : "
            f"{int(total_orders):,}"
        )
        print(
            f"High-discount share : "
            f"{exposure:.2f}%"
        )
        print("-" * 70)

    # =========================================================
    # PRICE / MARGIN ANALYSIS
    # =========================================================

    def analyze_margin_structure(self):
        """Identify structural pricing weakness."""

        required = [
            "Cost_Price",
            "Selling_Price",
            "Profit_Margin"
        ]

        missing = [
            col
            for col in required
            if col not in self.loss_products.columns
        ]

        if missing:
            raise ValueError(
                "loss_making_products.csv is missing columns: "
                f"{missing}"
            )

        avg_cost = pd.to_numeric(
            self.loss_products["Cost_Price"],
            errors="coerce"
        ).mean()

        avg_sell = pd.to_numeric(
            self.loss_products["Selling_Price"],
            errors="coerce"
        ).mean()

        avg_margin = pd.to_numeric(
            self.loss_products["Profit_Margin"],
            errors="coerce"
        ).mean()

        result = {
            "root_cause": "Insufficient pricing margin",

            "evidence": (
                f"Loss-making products have an average "
                f"cost price of ₹{avg_cost:,.2f} and "
                f"selling price of ₹{avg_sell:,.2f}, "
                f"resulting in an average profit margin "
                f"of {avg_margin:.2f}%."
            ),

            "severity": abs(avg_margin),

            "confidence": "High",
        }

        self.root_causes.append(result)

    # =========================================================
    # RANK ROOT CAUSES
    # =========================================================

    def rank_root_causes(self):
        """Rank detected root causes."""

        if not self.root_causes:
            raise ValueError(
                "No root causes have been detected."
            )

        ranked = sorted(
            self.root_causes,
            key=lambda x: x["severity"],
            reverse=True
        )

        for rank, cause in enumerate(
            ranked,
            start=1
        ):
            cause["rank"] = rank

        self.root_causes = ranked

        return ranked

    # =========================================================
    # RECOMMENDATIONS
    # =========================================================

    def generate_recommendations(self):
        """Generate business recommendations."""

        recommendations = [

            {
                "priority": 1,

                "action": (
                    "Reduce discounts on "
                    "loss-making products"
                ),

                "reason": (
                    "Profitability becomes negative "
                    "as discount levels increase, "
                    "particularly from 10% onward."
                ),
            },

            {
                "priority": 2,

                "action": (
                    "Review selling prices of "
                    "loss-making products"
                ),

                "reason": (
                    "Loss-making products have "
                    "substantially lower gross margins "
                    "than the overall product portfolio."
                ),
            },

            {
                "priority": 3,

                "action": (
                    "Introduce product-level "
                    "discount limits"
                ),

                "reason": (
                    "A blanket discount policy can "
                    "destroy margin on products with "
                    "already-low gross margins."
                ),
            },

            {
                "priority": 4,

                "action": (
                    "Monitor high-discount "
                    "orders separately"
                ),

                "reason": (
                    "High-discount orders represent "
                    "a large share of activity among "
                    "loss-making products."
                ),
            },

            {
                "priority": 5,

                "action": (
                    "Validate price elasticity "
                    "before implementation"
                ),

                "reason": (
                    "Scenario experiments assume "
                    "unchanged demand. Actual customer "
                    "response must be tested."
                ),
            },
        ]

        return pd.DataFrame(
            recommendations
        )

    # =========================================================
    # SAVE RESULTS
    # =========================================================

    def save_results(self):
        """Save root cause and recommendation outputs."""

        root_cause_df = pd.DataFrame(
            self.root_causes
        )

        recommendations_df = (
            self.generate_recommendations()
        )

        root_cause_path = (
            self.output_dir
            / "root_cause_analysis.csv"
        )

        recommendation_path = (
            self.output_dir
            / "recommendations.csv"
        )

        root_cause_df.to_csv(
            root_cause_path,
            index=False
        )

        recommendations_df.to_csv(
            recommendation_path,
            index=False
        )

        print()
        print("=" * 70)
        print("ROOT CAUSE ANALYSIS COMPLETE")
        print("=" * 70)

        print()
        print(
            f"Saved: {root_cause_path}"
        )

        print(
            f"Saved: {recommendation_path}"
        )

        return (
            root_cause_df,
            recommendations_df
        )

    # =========================================================
    # RUN COMPLETE ANALYSIS
    # =========================================================

    def run(self):
        """Run the complete root cause analysis pipeline."""

        print("=" * 70)
        print("AI ROOT CAUSE ANALYSIS ENGINE")
        print("=" * 70)

        self.load_data()

        self.analyze_product_losses()

        self.analyze_discount_impact()

        self.analyze_discount_exposure()

        self.analyze_margin_structure()

        self.rank_root_causes()

        return self.save_results()


# =============================================================
# MAIN
# =============================================================

if __name__ == "__main__":

    PROJECT_ROOT = Path(
        r"C:\Users\ambis\Desktop\AI-Root-Cause-Analysis-Agent"
    )

    PROCESSED_DIR = (
        PROJECT_ROOT
        / "data"
        / "processed"
    )

    OUTPUT_DIR = (
        PROJECT_ROOT
        / "outputs"
        / "reports"
    )

    engine = RootCauseEngine(
        processed_dir=PROCESSED_DIR,
        output_dir=OUTPUT_DIR
    )

    root_causes, recommendations = (
        engine.run()
    )

    print()
    print("=" * 70)
    print("TOP ROOT CAUSES")
    print("=" * 70)

    print(
        root_causes[
            [
                "rank",
                "root_cause",
                "confidence",
                "evidence"
            ]
        ].to_string(index=False)
    )

    print()
    print("=" * 70)
    print("RECOMMENDATIONS")
    print("=" * 70)

    print(
        recommendations.to_string(
            index=False
        )
    )