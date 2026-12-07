"""Core data validation, cleaning, financial reconciliation, analytics,
what-if simulation, and goal-seeking logic for the e-commerce profitability
decision-support application.

All computations are performed purely in memory on the passed DataFrame
without hard-coding dataset values or reading/writing local dataset files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_COLUMNS: list[str] = [
    "Order_ID",
    "Order_Date",
    "Order_Hour",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Returned",
    "Return_Reason",
    "Customer_Rating",
    "Contribution_Profit_INR",
]

NUMERIC_COLUMNS: list[str] = [
    "Order_Hour",
    "Units",
    "List_Price_INR",
    "Discount_Pct",
    "Gross_Sales_INR",
    "Net_Sales_INR",
    "Unit_Cost_INR",
    "Delivery_Cost_INR",
    "Return_Handling_Cost_INR",
    "Delivery_Distance_km",
    "Promised_Delivery_Hours",
    "Actual_Delivery_Hours",
    "Customer_Rating",
    "Contribution_Profit_INR",
]

STRING_COLUMNS: list[str] = [
    "Order_ID",
    "City",
    "Category",
    "Product",
    "Sales_Channel",
    "Campaign",
    "Returned",
    "Return_Reason",
]

CITY_ALIASES: dict[str, str] = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
}


class DataValidationError(ValueError):
    """Raised when an uploaded CSV fails schema or content validation."""


@dataclass
class ScenarioParams:
    """Decision variables and assumptions for what-if simulation."""

    discount_reduction_pp: float = 0.0
    return_reduction_pct: float = 0.0
    unit_cost_reduction_pct: float = 0.0
    delivery_cost_reduction_pct: float = 0.0
    return_handling_reduction_pct: float = 0.0
    promo_only_discount: bool = False
    demand_elasticity: float = 0.0


def validate_and_clean_df(raw_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate required columns/types, clean known data-quality issues in memory,
    and compute reconciled financial and operational fields.

    Returns (cleaned_df, quality_report).
    Raises DataValidationError with an actionable message if invalid.
    """
    if raw_df is None or raw_df.empty:
        raise DataValidationError(
            "The uploaded CSV file contains no data rows. Please upload a non-empty order dataset."
        )

    df = raw_df.copy()
    df.columns = [str(c).strip() for c in df.columns]

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise DataValidationError(
            "Missing required column(s): " + ", ".join(missing_cols) + "."
        )

    # Trim string columns while preserving NaNs
    for col in STRING_COLUMNS:
        mask = df[col].notna()
        df.loc[mask, col] = df.loc[mask, col].astype(str).str.strip()

    # Parse dates
    parsed_dates = pd.to_datetime(df["Order_Date"], errors="coerce")
    invalid_date_count = int(parsed_dates.isna().sum())
    if invalid_date_count == len(df):
        raise DataValidationError(
            "Column 'Order_Date' could not be parsed as valid dates in any row."
        )
    df["Order_Date_dt"] = parsed_dates
    df = df.loc[df["Order_Date_dt"].notna()].copy()

    # Parse numeric columns
    coerced_issues: dict[str, int] = {}
    for col in NUMERIC_COLUMNS:
        before_na = int(df[col].isna().sum())
        df[col] = pd.to_numeric(df[col], errors="coerce")
        after_na = int(df[col].isna().sum())
        if after_na > before_na:
            coerced_issues[col] = after_na - before_na

    # Essential financial fields must not be entirely missing
    essential_numeric = [
        "Units",
        "List_Price_INR",
        "Discount_Pct",
        "Gross_Sales_INR",
        "Net_Sales_INR",
        "Unit_Cost_INR",
        "Delivery_Cost_INR",
        "Return_Handling_Cost_INR",
    ]
    for col in essential_numeric:
        if df[col].isna().all():
            raise DataValidationError(
                f"Essential numeric column '{col}' contains no valid numeric values."
            )

    # Drop rows missing essential numeric fields
    rows_before_drop = len(df)
    df = df.dropna(subset=essential_numeric).copy()
    dropped_invalid_numeric_rows = rows_before_drop - len(df)
    if df.empty:
        raise DataValidationError(
            "No valid rows remain after removing rows with missing essential financial values."
        )

    # Normalize City aliases (e.g., Bangalore -> Bengaluru)
    city_lower = df["City"].fillna("Unknown").str.lower()
    mapped_cities = city_lower.map(CITY_ALIASES)
    city_alias_count = int(mapped_cities.notna().sum())
    df["City_Clean"] = np.where(
        mapped_cities.notna(), mapped_cities, df["City"].fillna("Unknown")
    )

    # Deduplicate exact duplicate Order_ID rows if any
    dup_order_ids = int(df["Order_ID"].duplicated().sum())
    if dup_order_ids > 0:
        df = df.drop_duplicates(subset=["Order_ID"], keep="first").copy()

    # Operational flags
    ret_norm = df["Returned"].fillna("No").astype(str).str.strip().str.lower()
    df["Is_Returned"] = ret_norm.isin(["yes", "true", "1", "y"])
    df["Return_Reason_Clean"] = np.where(
        df["Is_Returned"],
        df["Return_Reason"].fillna("Unspecified").replace("", "Unspecified"),
        "Not Returned",
    )

    df["Delivery_Delay_Hours"] = (
        df["Actual_Delivery_Hours"] - df["Promised_Delivery_Hours"]
    )
    df["Is_Late"] = df["Delivery_Delay_Hours"] > 0

    # Financial reconciliation (avoid double-counting: returned orders realize 0 revenue
    # while still incurring product COGS, outbound delivery, and return handling costs)
    df["Gross_Sales_Calc_INR"] = df["Units"] * df["List_Price_INR"]
    df["Discount_Amount_INR"] = df["Gross_Sales_INR"] - df["Net_Sales_INR"]
    df["Effective_Discount_Pct"] = np.where(
        df["Gross_Sales_INR"] > 0,
        (df["Discount_Amount_INR"] / df["Gross_Sales_INR"]) * 100.0,
        0.0,
    )
    df["Realized_Revenue_INR"] = np.where(df["Is_Returned"], 0.0, df["Net_Sales_INR"])
    df["Lost_Revenue_Returns_INR"] = np.where(
        df["Is_Returned"], df["Net_Sales_INR"], 0.0
    )
    df["Total_Product_Cost_INR"] = df["Units"] * df["Unit_Cost_INR"]
    df["Total_Direct_Cost_INR"] = (
        df["Total_Product_Cost_INR"]
        + df["Delivery_Cost_INR"]
        + df["Return_Handling_Cost_INR"]
    )
    df["Reconciled_Profit_INR"] = (
        df["Realized_Revenue_INR"] - df["Total_Direct_Cost_INR"]
    )

    reconcile_diff = (
        df["Contribution_Profit_INR"] - df["Reconciled_Profit_INR"]
    ).abs()
    max_reconcile_diff = float(reconcile_diff.max()) if len(df) else 0.0

    # Time helpers
    df["Order_Week"] = df["Order_Date_dt"].dt.to_period("W").dt.start_time

    quality_report: dict[str, Any] = {
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(df)),
        "invalid_dates_dropped": invalid_date_count,
        "invalid_numeric_rows_dropped": int(dropped_invalid_numeric_rows),
        "coerced_numeric_issues": coerced_issues,
        "duplicate_order_ids_removed": dup_order_ids,
        "city_aliases_normalized": city_alias_count,
        "missing_ratings": int(df["Customer_Rating"].isna().sum()),
        "max_profit_reconciliation_diff": max_reconcile_diff,
        "date_min": df["Order_Date_dt"].min().strftime("%Y-%m-%d"),
        "date_max": df["Order_Date_dt"].max().strftime("%Y-%m-%d"),
    }
    return df, quality_report


def compute_kpis(df: pd.DataFrame) -> dict[str, float]:
    """Compute core financial and operational KPIs from a cleaned DataFrame."""
    if df.empty:
        return {
            "orders": 0,
            "units": 0,
            "gross_sales": 0.0,
            "discount_amount": 0.0,
            "avg_discount_pct": 0.0,
            "booked_net_sales": 0.0,
            "lost_revenue_returns": 0.0,
            "realized_revenue": 0.0,
            "product_cost": 0.0,
            "delivery_cost": 0.0,
            "return_handling_cost": 0.0,
            "total_direct_cost": 0.0,
            "contribution_profit": 0.0,
            "margin_realized_pct": 0.0,
            "margin_booked_pct": 0.0,
            "returned_orders": 0,
            "return_rate_pct": 0.0,
            "loss_from_returns": 0.0,
            "late_orders": 0,
            "late_delivery_rate_pct": 0.0,
            "avg_delivery_delay_hours": 0.0,
            "avg_rating": float("nan"),
            "rating_count": 0,
        }

    orders = int(len(df))
    units = float(df["Units"].sum())
    gross_sales = float(df["Gross_Sales_INR"].sum())
    booked_net_sales = float(df["Net_Sales_INR"].sum())
    discount_amount = float(df["Discount_Amount_INR"].sum())
    realized_revenue = float(df["Realized_Revenue_INR"].sum())
    lost_revenue_returns = float(df["Lost_Revenue_Returns_INR"].sum())
    product_cost = float(df["Total_Product_Cost_INR"].sum())
    delivery_cost = float(df["Delivery_Cost_INR"].sum())
    return_handling_cost = float(df["Return_Handling_Cost_INR"].sum())
    total_direct_cost = float(df["Total_Direct_Cost_INR"].sum())
    contribution_profit = float(df["Reconciled_Profit_INR"].sum())

    margin_realized_pct = (
        (contribution_profit / realized_revenue) * 100.0
        if realized_revenue > 0
        else 0.0
    )
    margin_booked_pct = (
        (contribution_profit / booked_net_sales) * 100.0
        if booked_net_sales > 0
        else 0.0
    )
    avg_discount_pct = (
        (discount_amount / gross_sales) * 100.0 if gross_sales > 0 else 0.0
    )

    returned_orders = int(df["Is_Returned"].sum())
    return_rate_pct = (returned_orders / orders) * 100.0
    loss_from_returns = float(
        df.loc[df["Is_Returned"], "Reconciled_Profit_INR"].sum()
    )

    late_orders = int(df["Is_Late"].sum())
    late_delivery_rate_pct = (late_orders / orders) * 100.0
    avg_delivery_delay_hours = float(df["Delivery_Delay_Hours"].mean())

    valid_ratings = df["Customer_Rating"].dropna()
    avg_rating = float(valid_ratings.mean()) if len(valid_ratings) > 0 else float("nan")

    return {
        "orders": orders,
        "units": units,
        "gross_sales": gross_sales,
        "discount_amount": discount_amount,
        "avg_discount_pct": avg_discount_pct,
        "booked_net_sales": booked_net_sales,
        "lost_revenue_returns": lost_revenue_returns,
        "realized_revenue": realized_revenue,
        "product_cost": product_cost,
        "delivery_cost": delivery_cost,
        "return_handling_cost": return_handling_cost,
        "total_direct_cost": total_direct_cost,
        "contribution_profit": contribution_profit,
        "margin_realized_pct": margin_realized_pct,
        "margin_booked_pct": margin_booked_pct,
        "returned_orders": returned_orders,
        "return_rate_pct": return_rate_pct,
        "loss_from_returns": loss_from_returns,
        "late_orders": late_orders,
        "late_delivery_rate_pct": late_delivery_rate_pct,
        "avg_delivery_delay_hours": avg_delivery_delay_hours,
        "avg_rating": avg_rating,
        "rating_count": int(len(valid_ratings)),
    }


def compute_group_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Aggregate financial and operational metrics by a dimension column."""
    if df.empty or group_col not in df.columns:
        return pd.DataFrame()

    grouped = (
        df.groupby(group_col, dropna=False)
        .agg(
            Orders=("Order_ID", "count"),
            Units=("Units", "sum"),
            Gross_Sales_INR=("Gross_Sales_INR", "sum"),
            Booked_Net_Sales_INR=("Net_Sales_INR", "sum"),
            Realized_Revenue_INR=("Realized_Revenue_INR", "sum"),
            Product_Cost_INR=("Total_Product_Cost_INR", "sum"),
            Delivery_Cost_INR=("Delivery_Cost_INR", "sum"),
            Return_Handling_Cost_INR=("Return_Handling_Cost_INR", "sum"),
            Contribution_Profit_INR=("Reconciled_Profit_INR", "sum"),
            Avg_Discount_Pct=("Discount_Pct", "mean"),
            Return_Rate_Pct=("Is_Returned", lambda s: s.mean() * 100.0),
            Late_Delivery_Pct=("Is_Late", lambda s: s.mean() * 100.0),
            Avg_Rating=("Customer_Rating", "mean"),
        )
        .reset_index()
    )

    grouped["Margin_Realized_Pct"] = np.where(
        grouped["Realized_Revenue_INR"] > 0,
        (grouped["Contribution_Profit_INR"] / grouped["Realized_Revenue_INR"]) * 100.0,
        0.0,
    )
    grouped["Margin_Booked_Pct"] = np.where(
        grouped["Booked_Net_Sales_INR"] > 0,
        (grouped["Contribution_Profit_INR"] / grouped["Booked_Net_Sales_INR"]) * 100.0,
        0.0,
    )
    return grouped.sort_values("Contribution_Profit_INR", ascending=True).reset_index(
        drop=True
    )


def compute_management_insights(df: pd.DataFrame) -> list[str]:
    """Generate concise, data-driven managerial insights from the active dataset.
    Nothing is hard-coded; all figures and segment names are computed dynamically.
    """
    if df.empty:
        return ["No orders match the current filter selection."]

    kpis = compute_kpis(df)
    insights: list[str] = []

    # 1. Overall topline vs profitability & return erosion
    discount_share = (
        (kpis["discount_amount"] / kpis["gross_sales"]) * 100.0
        if kpis["gross_sales"] > 0
        else 0.0
    )
    insights.append(
        f"**Top-Line vs. Realized Profitability:** Across {kpis['orders']:,} orders, "
        f"Gross Sales of ₹{kpis['gross_sales']:,.0f} shrink by {discount_share:.1f}% in discounts "
        f"(₹{kpis['discount_amount']:,.0f}) and ₹{kpis['lost_revenue_returns']:,.0f} in refunded returns, "
        f"leaving ₹{kpis['realized_revenue']:,.0f} in Realized Net Revenue and "
        f"₹{kpis['contribution_profit']:,.0f} in Contribution Profit "
        f"({kpis['margin_realized_pct']:.1f}% margin on realized revenue)."
    )

    # 2. Return drag
    insights.append(
        f"**Return Cost Drag:** {kpis['returned_orders']:,} returned orders "
        f"({kpis['return_rate_pct']:.1f}% return rate) generated "
        f"₹{kpis['loss_from_returns']:,.0f} in net contribution loss because refunded orders "
        f"still incur product COGS, outbound delivery, and ₹{kpis['return_handling_cost']:,.0f} in return handling."
    )

    # 3. Campaign spread
    camp_df = compute_group_summary(df, "Campaign")
    if len(camp_df) >= 2:
        worst_camp = camp_df.iloc[0]
        best_camp = camp_df.iloc[-1]
        insights.append(
            f"**Campaign Performance Gap:** '{worst_camp['Campaign']}' is the lowest-profit campaign "
            f"(₹{worst_camp['Contribution_Profit_INR']:,.0f}, {worst_camp['Margin_Realized_Pct']:.1f}% margin, "
            f"{worst_camp['Avg_Discount_Pct']:.1f}% avg discount, {worst_camp['Return_Rate_Pct']:.1f}% return rate), "
            f"whereas '{best_camp['Campaign']}' delivers ₹{best_camp['Contribution_Profit_INR']:,.0f} "
            f"({best_camp['Margin_Realized_Pct']:.1f}% margin)."
        )

    # 4. Category & Product
    cat_df = compute_group_summary(df, "Category")
    if len(cat_df) >= 1:
        highest_ret_cat = cat_df.sort_values("Return_Rate_Pct", ascending=False).iloc[0]
        lowest_margin_cat = cat_df.sort_values("Margin_Realized_Pct", ascending=True).iloc[0]
        best_margin_cat = cat_df.sort_values("Margin_Realized_Pct", ascending=False).iloc[0]
        insights.append(
            f"**Category Mix:** '{highest_ret_cat['Category']}' has the highest return rate "
            f"({highest_ret_cat['Return_Rate_Pct']:.1f}%), while '{lowest_margin_cat['Category']}' "
            f"posts the lowest realized margin ({lowest_margin_cat['Margin_Realized_Pct']:.1f}%). "
            f"'{best_margin_cat['Category']}' leads on margin at {best_margin_cat['Margin_Realized_Pct']:.1f}%."
        )

    # 5. Channel comparison
    chan_df = compute_group_summary(df, "Sales_Channel")
    if len(chan_df) >= 2:
        worst_ch = chan_df.sort_values("Margin_Realized_Pct", ascending=True).iloc[0]
        best_ch = chan_df.sort_values("Margin_Realized_Pct", ascending=False).iloc[0]
        insights.append(
            f"**Channel Economics:** '{worst_ch['Sales_Channel']}' trails at "
            f"{worst_ch['Margin_Realized_Pct']:.1f}% margin ({worst_ch['Return_Rate_Pct']:.1f}% return rate), "
            f"compared with '{best_ch['Sales_Channel']}' at {best_ch['Margin_Realized_Pct']:.1f}% margin."
        )

    # 6. Late delivery association (carefully framed as observed association, not causation)
    late_df = df.loc[df["Is_Late"]]
    ontime_df = df.loc[~df["Is_Late"]]
    if len(late_df) > 0 and len(ontime_df) > 0:
        late_ret = float(late_df["Is_Returned"].mean() * 100.0)
        ontime_ret = float(ontime_df["Is_Returned"].mean() * 100.0)
        late_rat = float(late_df["Customer_Rating"].mean())
        ontime_rat = float(ontime_df["Customer_Rating"].mean())
        rating_note = ""
        if not np.isnan(late_rat) and not np.isnan(ontime_rat):
            rating_note = f" and lower average ratings ({late_rat:.2f} vs. {ontime_rat:.2f})"
        insights.append(
            f"**Delivery Timeliness Association:** {kpis['late_delivery_rate_pct']:.1f}% of orders "
            f"arrived after promised hours. Late orders are associated with higher return rates "
            f"({late_ret:.1f}% vs. {ontime_ret:.1f}% on-time){rating_note}."
        )

    return insights


def simulate_scenario(df: pd.DataFrame, params: ScenarioParams) -> dict[str, Any]:
    """Simulate a hypothetical scenario on df without double-counting benefits.

    Interactions accounted for:
    - Discount reduction increases Net Sales on non-returned (and saved-return) orders.
      When discount_reduction_pp == 0, exact Net_Sales_INR is preserved.
    - Demand elasticity (if > 0) scales expected order/unit volume when effective
      realized price increases due to lower discounts.
    - Return rate reduction converts a fraction `r` of returned orders into realized
      sales at the *scenario* Net Sales (avoiding double-counting) and avoids `r`
      of their Return_Handling_Cost_INR.
    - Return handling cost reduction applies only to the *remaining* `(1 - r)` returns.
    - Unit cost and delivery cost reductions apply to the scenario volume.
    """
    if df.empty:
        empty_kpis = compute_kpis(df)
        return {"kpis": empty_kpis, "scenario_orders": 0.0}

    gross = df["Gross_Sales_INR"].to_numpy(dtype=float)
    net_base = df["Net_Sales_INR"].to_numpy(dtype=float)
    prod_cost_base = df["Total_Product_Cost_INR"].to_numpy(dtype=float)
    deliv_cost_base = df["Delivery_Cost_INR"].to_numpy(dtype=float)
    ret_handle_base = df["Return_Handling_Cost_INR"].to_numpy(dtype=float)
    is_ret = df["Is_Returned"].to_numpy(dtype=bool)
    units_base = df["Units"].to_numpy(dtype=float)

    if params.promo_only_discount:
        promo_mask = (
            df["Campaign"].fillna("No Campaign").str.strip().str.lower()
            != "no campaign"
        ).to_numpy(dtype=bool)
    else:
        promo_mask = np.ones(len(df), dtype=bool)

    # 1. Discount adjustment (exact preservation when discount_reduction_pp == 0)
    if params.discount_reduction_pp == 0.0:
        net_scen = net_base.copy()
        vol_factor = np.ones(len(df), dtype=float)
    else:
        eff_disc = np.where(gross > 0, (1.0 - net_base / gross) * 100.0, 0.0)
        delta_pp = np.where(promo_mask, params.discount_reduction_pp, 0.0)
        new_disc = np.clip(eff_disc - delta_pp, 0.0, 100.0)
        net_scen = np.where(gross > 0, gross * (1.0 - new_disc / 100.0), net_base)

        if params.demand_elasticity > 0.0:
            # Price ratio = new_price / old_price = net_scen / net_base
            price_ratio = np.where(net_base > 0, net_scen / net_base, 1.0)
            # Constant-elasticity / linear-clipped demand response: (price_ratio)^(-elasticity)
            vol_factor = np.where(
                price_ratio > 0, np.power(price_ratio, -params.demand_elasticity), 1.0
            )
            vol_factor = np.clip(vol_factor, 0.1, 2.0)
        else:
            vol_factor = np.ones(len(df), dtype=float)

    # 2. Return rate reduction (relative reduction r in [0, 1])
    r = np.clip(params.return_reduction_pct / 100.0, 0.0, 1.0)
    # Probability an order remains returned in scenario
    ret_prob_scen = np.where(is_ret, 1.0 - r, 0.0)
    realized_prob_scen = 1.0 - ret_prob_scen

    # 3. Cost reductions
    prod_mult = 1.0 - np.clip(params.unit_cost_reduction_pct / 100.0, 0.0, 1.0)
    deliv_mult = 1.0 - np.clip(params.delivery_cost_reduction_pct / 100.0, 0.0, 1.0)
    ret_handle_mult = 1.0 - np.clip(
        params.return_handling_reduction_pct / 100.0, 0.0, 1.0
    )

    gross_total = float(np.sum(gross * vol_factor))
    booked_net_total = float(np.sum(net_scen * vol_factor))
    discount_amount_total = gross_total - booked_net_total
    realized_revenue_total = float(np.sum(net_scen * realized_prob_scen * vol_factor))
    lost_revenue_returns_total = booked_net_total - realized_revenue_total

    product_cost_total = float(np.sum(prod_cost_base * prod_mult * vol_factor))
    delivery_cost_total = float(np.sum(deliv_cost_base * deliv_mult * vol_factor))
    # Return handling cost scales with remaining return probability (1 - r) AND ret_handle_mult
    return_handling_total = float(
        np.sum(ret_handle_base * (1.0 - r) * ret_handle_mult * vol_factor)
    )
    total_direct_cost = product_cost_total + delivery_cost_total + return_handling_total
    contribution_profit = realized_revenue_total - total_direct_cost

    scen_orders = float(np.sum(vol_factor))
    scen_units = float(np.sum(units_base * vol_factor))
    scen_returned_orders = float(np.sum(ret_prob_scen * vol_factor))

    margin_realized_pct = (
        (contribution_profit / realized_revenue_total) * 100.0
        if realized_revenue_total > 0
        else 0.0
    )
    margin_booked_pct = (
        (contribution_profit / booked_net_total) * 100.0
        if booked_net_total > 0
        else 0.0
    )
    return_rate_pct = (
        (scen_returned_orders / scen_orders) * 100.0 if scen_orders > 0 else 0.0
    )
    avg_discount_pct = (
        (discount_amount_total / gross_total) * 100.0 if gross_total > 0 else 0.0
    )

    return {
        "kpis": {
            "orders": scen_orders,
            "units": scen_units,
            "gross_sales": gross_total,
            "discount_amount": discount_amount_total,
            "avg_discount_pct": avg_discount_pct,
            "booked_net_sales": booked_net_total,
            "lost_revenue_returns": lost_revenue_returns_total,
            "realized_revenue": realized_revenue_total,
            "product_cost": product_cost_total,
            "delivery_cost": delivery_cost_total,
            "return_handling_cost": return_handling_total,
            "total_direct_cost": total_direct_cost,
            "contribution_profit": contribution_profit,
            "margin_realized_pct": margin_realized_pct,
            "margin_booked_pct": margin_booked_pct,
            "returned_orders": scen_returned_orders,
            "return_rate_pct": return_rate_pct,
        },
        "scenario_orders": scen_orders,
    }


def solve_goal_seek(
    df: pd.DataFrame,
    target_metric: str,
    target_value: float,
    max_bounds: dict[str, float],
    promo_only_discount: bool = False,
    demand_elasticity: float = 0.0,
) -> dict[str, Any]:
    """Find feasible intervention levels within max_bounds to achieve target_value.

    target_metric: 'profit' (Contribution Profit INR) or 'margin' (Margin on Realized Rev %)
    Distinguishes:
      - 'already_achieved': baseline already meets or exceeds target_value
      - 'achieved': balanced solution found within bounds
      - 'proven_unattainable': mathematically impossible within bounds (e.g., monotonicity
        at elasticity=0 proves max bound < target, or margin >= 100%)
      - 'not_found': search did not find a solution under non-monotonic elasticity
    """
    if df.empty:
        return {
            "status": "proven_unattainable",
            "message": "No orders in the current filtered selection.",
            "params": ScenarioParams(),
            "result": simulate_scenario(df, ScenarioParams()),
            "single_lever": [],
        }

    def eval_metric(p: ScenarioParams) -> tuple[float, dict[str, Any]]:
        sim = simulate_scenario(df, p)
        val = (
            sim["kpis"]["contribution_profit"]
            if target_metric == "profit"
            else sim["kpis"]["margin_realized_pct"]
        )
        return val, sim

    base_params = ScenarioParams(
        promo_only_discount=promo_only_discount,
        demand_elasticity=demand_elasticity,
    )
    base_val, base_sim = eval_metric(base_params)

    if base_val >= target_value - 1e-6:
        return {
            "status": "already_achieved",
            "message": "The current baseline already meets or exceeds your target.",
            "params": base_params,
            "result": base_sim,
            "single_lever": [],
        }

    #Impossible margin check
    if target_metric == "margin" and target_value >= 100.0:
        return {
            "status": "proven_unattainable",
            "message": "A contribution margin of 100% or higher is mathematically unattainable when positive product or delivery costs exist.",
            "params": base_params,
            "result": base_sim,
            "single_lever": [],
        }

    # Helper to build scaled ScenarioParams for alpha in [0, 1]
    def scaled_params(alpha: float) -> ScenarioParams:
        return ScenarioParams(
            discount_reduction_pp=alpha * max_bounds.get("discount_reduction_pp", 0.0),
            return_reduction_pct=alpha * max_bounds.get("return_reduction_pct", 0.0),
            unit_cost_reduction_pct=alpha * max_bounds.get("unit_cost_reduction_pct", 0.0),
            delivery_cost_reduction_pct=alpha
            * max_bounds.get("delivery_cost_reduction_pct", 0.0),
            return_handling_reduction_pct=alpha
            * max_bounds.get("return_handling_reduction_pct", 0.0),
            promo_only_discount=promo_only_discount,
            demand_elasticity=demand_elasticity,
        )

    # Check single-lever feasibility
    lever_defs = [
        ("discount_reduction_pp", "Discount Reduction (pp)"),
        ("return_reduction_pct", "Return Rate Reduction (%)"),
        ("unit_cost_reduction_pct", "Unit Product Cost Reduction (%)"),
        ("delivery_cost_reduction_pct", "Delivery Cost Reduction (%)"),
        ("return_handling_reduction_pct", "Return Handling Cost Reduction (%)"),
    ]
    single_lever_rows: list[dict[str, Any]] = []
    for key, label in lever_defs:
        ub = max_bounds.get(key, 0.0)
        p_max = ScenarioParams(
            **{
                **{k: 0.0 for k, _ in lever_defs},
                key: ub,
                "promo_only_discount": promo_only_discount,
                "demand_elasticity": demand_elasticity,
            }
        )
        max_v, _ = eval_metric(p_max)
        needed_val: float | None = None
        if max_v >= target_value - 1e-6 and ub > 0:
            lo, hi = 0.0, 1.0
            for _ in range(30):
                mid = 0.5 * (lo + hi)
                p_mid = ScenarioParams(
                    **{
                        **{k: 0.0 for k, _ in lever_defs},
                        key: mid * ub,
                        "promo_only_discount": promo_only_discount,
                        "demand_elasticity": demand_elasticity,
                    }
                )
                v_mid, _ = eval_metric(p_mid)
                if v_mid >= target_value:
                    hi = mid
                else:
                    lo = mid
            needed_val = hi * ub
        single_lever_rows.append(
            {
                "Lever": label,
                "Max Bound": ub,
                "Achievable Alone": max_v >= target_value - 1e-6,
                "Required Level Alone": needed_val,
                "Metric at Max Bound": max_v,
            }
        )

    # Evaluate max bounds corner
    max_params = scaled_params(1.0)
    max_val, max_sim = eval_metric(max_params)

    # If elasticity == 0, metric is monotonically non-decreasing in all levers
    if demand_elasticity == 0.0:
        if max_val < target_value - 1e-6:
            return {
                "status": "proven_unattainable",
                "message": (
                    "Proven unattainable within the specified intervention limits: "
                    "even setting all decision variables to their maximum bounds yields "
                    f"{max_val:,.2f} (below target {target_value:,.2f})."
                ),
                "params": max_params,
                "result": max_sim,
                "single_lever": single_lever_rows,
            }
        # Binary search along alpha in [0, 1] for minimum balanced effort
        lo, hi = 0.0, 1.0
        for _ in range(35):
            mid = 0.5 * (lo + hi)
            v_mid, _ = eval_metric(scaled_params(mid))
            if v_mid >= target_value:
                hi = mid
            else:
                lo = mid
        sol_params = scaled_params(hi)
        _, sol_sim = eval_metric(sol_params)
        return {
            "status": "achieved",
            "message": f"Target achieved with a balanced {hi * 100.0:.1f}% utilization of the configured intervention limits.",
            "params": sol_params,
            "result": sol_sim,
            "single_lever": single_lever_rows,
        }

    # With demand_elasticity > 0, discount reduction may be non-monotonic.
    # Search over discount_reduction_pp grid + binary search on remaining levers.
    best_params: ScenarioParams | None = None
    best_sim: dict[str, Any] | None = None
    best_effort = float("inf")
    best_achieved_val = base_val

    disc_ub = max_bounds.get("discount_reduction_pp", 0.0)
    disc_grid = np.linspace(0.0, disc_ub, 21) if disc_ub > 0 else [0.0]

    for d_val in disc_grid:
        # Test full other levers with this d_val
        p_full = ScenarioParams(
            discount_reduction_pp=float(d_val),
            return_reduction_pct=max_bounds.get("return_reduction_pct", 0.0),
            unit_cost_reduction_pct=max_bounds.get("unit_cost_reduction_pct", 0.0),
            delivery_cost_reduction_pct=max_bounds.get("delivery_cost_reduction_pct", 0.0),
            return_handling_reduction_pct=max_bounds.get(
                "return_handling_reduction_pct", 0.0
            ),
            promo_only_discount=promo_only_discount,
            demand_elasticity=demand_elasticity,
        )
        v_full, sim_full = eval_metric(p_full)
        if v_full > best_achieved_val:
            best_achieved_val = v_full
            best_sim = sim_full
            best_params = p_full

        if v_full >= target_value - 1e-6:
            # Binary search on beta in [0, 1] for the other 4 levers
            lo, hi = 0.0, 1.0
            for _ in range(25):
                mid = 0.5 * (lo + hi)
                p_mid = ScenarioParams(
                    discount_reduction_pp=float(d_val),
                    return_reduction_pct=mid * max_bounds.get("return_reduction_pct", 0.0),
                    unit_cost_reduction_pct=mid
                    * max_bounds.get("unit_cost_reduction_pct", 0.0),
                    delivery_cost_reduction_pct=mid
                    * max_bounds.get("delivery_cost_reduction_pct", 0.0),
                    return_handling_reduction_pct=mid
                    * max_bounds.get("return_handling_reduction_pct", 0.0),
                    promo_only_discount=promo_only_discount,
                    demand_elasticity=demand_elasticity,
                )
                v_mid, _ = eval_metric(p_mid)
                if v_mid >= target_value:
                    hi = mid
                else:
                    lo = mid
            effort = (float(d_val) / disc_ub if disc_ub > 0 else 0.0) + 4.0 * hi
            if effort < best_effort:
                best_effort = effort
                sol_p = ScenarioParams(
                    discount_reduction_pp=float(d_val),
                    return_reduction_pct=hi * max_bounds.get("return_reduction_pct", 0.0),
                    unit_cost_reduction_pct=hi
                    * max_bounds.get("unit_cost_reduction_pct", 0.0),
                    delivery_cost_reduction_pct=hi
                    * max_bounds.get("delivery_cost_reduction_pct", 0.0),
                    return_handling_reduction_pct=hi
                    * max_bounds.get("return_handling_reduction_pct", 0.0),
                    promo_only_discount=promo_only_discount,
                    demand_elasticity=demand_elasticity,
                )
                _, sol_s = eval_metric(sol_p)
                best_params = sol_p
                best_sim = sol_s

    if best_effort < float("inf") and best_params is not None and best_sim is not None:
        return {
            "status": "achieved",
            "message": "Feasible solution found within the configured intervention limits and demand elasticity.",
            "params": best_params,
            "result": best_sim,
            "single_lever": single_lever_rows,
        }

    # Check if unattainable even at zero elasticity
    p_zero_elast = ScenarioParams(
        discount_reduction_pp=max_bounds.get("discount_reduction_pp", 0.0),
        return_reduction_pct=max_bounds.get("return_reduction_pct", 0.0),
        unit_cost_reduction_pct=max_bounds.get("unit_cost_reduction_pct", 0.0),
        delivery_cost_reduction_pct=max_bounds.get("delivery_cost_reduction_pct", 0.0),
        return_handling_reduction_pct=max_bounds.get(
            "return_handling_reduction_pct", 0.0
        ),
        promo_only_discount=promo_only_discount,
        demand_elasticity=0.0,
    )
    zero_elast_max_val, _ = eval_metric(p_zero_elast)
    if zero_elast_max_val < target_value - 1e-6:
        return {
            "status": "proven_unattainable",
            "message": (
                "Proven unattainable within the specified intervention limits even without "
                f"demand loss (upper bound is {zero_elast_max_val:,.2f} vs. target {target_value:,.2f})."
            ),
            "params": best_params or max_params,
            "result": best_sim or max_sim,
            "single_lever": single_lever_rows,
        }

    return {
        "status": "not_found",
        "message": (
            "The grid/binary search did not find a feasible solution under the current "
            f"demand elasticity ({demand_elasticity:.2f}) and intervention bounds "
            f"(best found: {best_achieved_val:,.2f} vs. target {target_value:,.2f}). "
            "Try widening bounds or adjusting the elasticity assumption."
        ),
        "params": best_params or max_params,
        "result": best_sim or max_sim,
        "single_lever": single_lever_rows,
    }
