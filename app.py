"""Streamlit Management Decision-Support Application for E-Commerce Profitability.

Processes user-uploaded CSV datasets strictly in server session memory without
reading local datasets, writing uploads to disk, or sharing cached user data
across sessions.
"""

from __future__ import annotations

import hashlib
import io
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from analytics import (
    REQUIRED_COLUMNS,
    DataValidationError,
    ScenarioParams,
    compute_group_summary,
    compute_kpis,
    compute_management_insights,
    simulate_scenario,
    solve_goal_seek,
    validate_and_clean_df,
)

st.set_page_config(
    page_title="E-Commerce Profitability Decision Support",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

UPLOAD_SESSION_KEYS = [
    "upload_signature",
    "clean_df",
    "quality_report",
    "upload_error",
    "filter_dates",
    "filter_cities",
    "filter_categories",
    "filter_products",
    "filter_channels",
    "filter_campaigns",
]


def _clear_upload_state() -> None:
    """Clear all session-specific dataset and filter state."""
    for key in UPLOAD_SESSION_KEYS:
        if key in st.session_state:
            del st.session_state[key]


def _format_inr(val: float) -> str:
    """Format INR currency compactly and consistently."""
    if abs(val) >= 1e7:
        return f"₹{val / 1e7:,.2f} Cr"
    if abs(val) >= 1e5:
        return f"₹{val / 1e5:,.2f} L"
    return f"₹{val:,.0f}"


def _load_uploaded_csv(uploaded_file: Any) -> None:
    """Read, validate, and clean an uploaded CSV in session memory only."""
    raw_bytes = uploaded_file.getvalue()
    sig = (
        uploaded_file.name,
        len(raw_bytes),
        hashlib.sha256(raw_bytes).hexdigest(),
    )
    if st.session_state.get("upload_signature") == sig:
        return

    # New or replaced upload: clear previous state first
    _clear_upload_state()
    st.session_state["upload_signature"] = sig

    try:
        raw_df = pd.read_csv(io.BytesIO(raw_bytes))
        clean_df, quality_report = validate_and_clean_df(raw_df)
        st.session_state["clean_df"] = clean_df
        st.session_state["quality_report"] = quality_report
        st.session_state["upload_error"] = None
    except DataValidationError as exc:
        st.session_state["upload_error"] = str(exc)
    except (UnicodeDecodeError, pd.errors.EmptyDataError, pd.errors.ParserError) as exc:
        st.session_state["upload_error"] = (
            f"Could not parse the uploaded file as a valid UTF-8 CSV ({exc}). "
            "Please check the file format and delimiter."
        )
    except Exception as exc:
        st.session_state["upload_error"] = f"Unexpected error reading CSV: {exc}"


def _render_upload_instructions() -> None:
    """Display clear instructions when no dataset is loaded."""
    st.info(
        "**Upload an order dataset CSV** using the uploader in the sidebar (or below) to begin. "
        "No local dataset is pre-loaded; all analysis is computed dynamically from your uploaded file."
    )
    with st.expander("Expected CSV Schema (Required Columns)", expanded=False):
        st.markdown(
            "Any compatible CSV filename is accepted as long as it contains these columns:"
        )
        st.code(", ".join(REQUIRED_COLUMNS), language="text")


def _render_sidebar_filters(df: pd.DataFrame) -> pd.DataFrame:
    """Render dynamic sidebar filters and return the filtered DataFrame."""
    st.sidebar.header("Segment Filters")

    min_date = df["Order_Date_dt"].min().date()
    max_date = df["Order_Date_dt"].max().date()

    if "filter_dates" not in st.session_state:
        st.session_state["filter_dates"] = (min_date, max_date)

    date_sel = st.sidebar.date_input(
        "Order Date Range",
        value=st.session_state["filter_dates"],
        min_value=min_date,
        max_value=max_date,
        key="date_input_widget",
    )
    if isinstance(date_sel, tuple) and len(date_sel) == 2:
        start_d, end_d = date_sel
    else:
        start_d, end_d = min_date, max_date

    cities = sorted(df["City_Clean"].dropna().unique().tolist())
    categories = sorted(df["Category"].dropna().unique().tolist())
    products = sorted(df["Product"].dropna().unique().tolist())
    channels = sorted(df["Sales_Channel"].dropna().unique().tolist())
    campaigns = sorted(df["Campaign"].dropna().unique().tolist())

    sel_cities = st.sidebar.multiselect("City", cities, default=cities, key="ms_cities")
    sel_categories = st.sidebar.multiselect(
        "Category", categories, default=categories, key="ms_categories"
    )
    sel_products = st.sidebar.multiselect(
        "Product", products, default=products, key="ms_products"
    )
    sel_channels = st.sidebar.multiselect(
        "Sales Channel", channels, default=channels, key="ms_channels"
    )
    sel_campaigns = st.sidebar.multiselect(
        "Campaign", campaigns, default=campaigns, key="ms_campaigns"
    )

    mask = (
        (df["Order_Date_dt"].dt.date >= start_d)
        & (df["Order_Date_dt"].dt.date <= end_d)
        & (df["City_Clean"].isin(sel_cities))
        & (df["Category"].isin(sel_categories))
        & (df["Product"].isin(sel_products))
        & (df["Sales_Channel"].isin(sel_channels))
        & (df["Campaign"].isin(sel_campaigns))
    )
    return df.loc[mask].copy()


def _render_overview_tab(
    filtered_df: pd.DataFrame, kpis: dict[str, float], quality_report: dict[str, Any]
) -> None:
    """Tab 1: KPIs, Management Insights, Financial Reconciliation, Data Quality."""
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Gross Sales", _format_inr(kpis["gross_sales"]), f"{kpis['orders']:,} orders")
    c2.metric(
        "Booked Net Sales",
        _format_inr(kpis["booked_net_sales"]),
        f"-{kpis['avg_discount_pct']:.1f}% avg discount",
    )
    c3.metric(
        "Realized Net Revenue",
        _format_inr(kpis["realized_revenue"]),
        f"-{_format_inr(kpis['lost_revenue_returns'])} returns",
    )
    c4.metric(
        "Contribution Profit",
        _format_inr(kpis["contribution_profit"]),
        f"{kpis['margin_realized_pct']:.1f}% realized margin",
    )

    c5, c6, c7, c8 = st.columns(4)
    c5.metric(
        "Profit Margin (Realized)",
        f"{kpis['margin_realized_pct']:.2f}%",
        f"{kpis['margin_booked_pct']:.2f}% on booked net",
    )
    c6.metric(
        "Return Rate",
        f"{kpis['return_rate_pct']:.2f}%",
        f"{kpis['returned_orders']:,} returned orders",
    )
    c7.metric(
        "Late Delivery Rate",
        f"{kpis['late_delivery_rate_pct']:.1f}%",
        f"{kpis['avg_delivery_delay_hours']:+.1f}h avg vs. promise",
    )
    rating_str = (
        f"{kpis['avg_rating']:.2f} / 5.0"
        if not np.isnan(kpis["avg_rating"])
        else "N/A"
    )
    c8.metric(
        "Customer Rating",
        rating_str,
        f"{kpis['rating_count']:,} rated orders",
    )

    st.divider()
    st.subheader("Management Insights")
    for item in compute_management_insights(filtered_df):
        st.markdown(f"- {item}")

    st.divider()
    col_wf, col_def = st.columns([3, 2])
    with col_wf:
        st.subheader("Financial Reconciliation Waterfall")
        fig_wf = go.Figure(
            go.Waterfall(
                orientation="v",
                measure=[
                    "absolute",
                    "relative",
                    "total",
                    "relative",
                    "total",
                    "relative",
                    "relative",
                    "relative",
                    "total",
                ],
                x=[
                    "Gross Sales",
                    "Discounts",
                    "Booked Net Sales",
                    "Return Refunds",
                    "Realized Revenue",
                    "Product COGS",
                    "Delivery Cost",
                    "Return Handling",
                    "Contribution Profit",
                ],
                y=[
                    kpis["gross_sales"],
                    -kpis["discount_amount"],
                    0,
                    -kpis["lost_revenue_returns"],
                    0,
                    -kpis["product_cost"],
                    -kpis["delivery_cost"],
                    -kpis["return_handling_cost"],
                    0,
                ],
                connector={"line": {"color": "rgb(120, 120, 120)"}},
                decreasing={"marker": {"color": "#d62728"}},
                increasing={"marker": {"color": "#2ca02c"}},
                totals={"marker": {"color": "#1f77b4"}},
            )
        )
        fig_wf.update_layout(
            height=420,
            margin=dict(l=20, r=20, t=30, b=20),
            yaxis_title="Amount (INR)",
        )
        st.plotly_chart(fig_wf, use_container_width=True)

    with col_def:
        st.subheader("Financial Definitions & Logic")
        st.markdown(
            """
- **Gross Sales** = `Units × List_Price_INR`
- **Discounts** = `Gross Sales − Net_Sales_INR`
- **Booked Net Sales** = `Net_Sales_INR` (before returns)
- **Realized Net Revenue** = `Net_Sales_INR` for **non-returned** orders (`₹0` for returned orders, as revenue is refunded).
- **Direct Costs** = `(Units × Unit_Cost_INR) + Delivery_Cost_INR + Return_Handling_Cost_INR` (incurred even on returned orders).
- **Contribution Profit** = `Realized Net Revenue − Direct Costs`
- **Profit Margin Denominator**: Primary margin is **Contribution Profit ÷ Realized Net Revenue** (also shown alongside Margin on Booked Net Sales for reference).
            """
        )

    with st.expander("Data Quality & Cleaning Summary (In-Memory)", expanded=False):
        q1, q2, q3, q4 = st.columns(4)
        q1.metric("Raw Rows", f"{quality_report['raw_rows']:,}")
        q2.metric("Clean Rows", f"{quality_report['clean_rows']:,}")
        q3.metric(
            "City Aliases Normalized", f"{quality_report['city_aliases_normalized']:,}"
        )
        q4.metric("Missing Ratings", f"{quality_report['missing_ratings']:,}")
        st.caption(
            f"Date span: {quality_report['date_min']} to {quality_report['date_max']} | "
            f"Duplicates removed: {quality_report['duplicate_order_ids_removed']} | "
            f"Max profit reconciliation diff: ₹{quality_report['max_profit_reconciliation_diff']:.4f}"
        )


def _render_diagnostics_tab(filtered_df: pd.DataFrame) -> None:
    """Tab 2: Segment profitability, discount/return/delivery diagnostics, trends."""
    dim_map = {
        "Campaign": "Campaign",
        "Category": "Category",
        "Sales Channel": "Sales_Channel",
        "City": "City_Clean",
        "Product": "Product",
    }
    selected_label = st.selectbox(
        "Breakdown Dimension", list(dim_map.keys()), index=0
    )
    dim_col = dim_map[selected_label]
    seg_df = compute_group_summary(filtered_df, dim_col)

    col_a, col_b = st.columns(2)
    with col_a:
        fig_prof = px.bar(
            seg_df,
            x="Contribution_Profit_INR",
            y=dim_col,
            orientation="h",
            color="Margin_Realized_Pct",
            color_continuous_scale="RdYlGn",
            title=f"Contribution Profit & Margin (%) by {selected_label}",
            labels={
                "Contribution_Profit_INR": "Contribution Profit (INR)",
                "Margin_Realized_Pct": "Margin (%)",
            },
        )
        fig_prof.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_prof, use_container_width=True)

    with col_b:
        fig_ret = px.scatter(
            seg_df,
            x="Avg_Discount_Pct",
            y="Margin_Realized_Pct",
            size="Realized_Revenue_INR",
            color="Return_Rate_Pct",
            hover_name=dim_col,
            color_continuous_scale="Reds",
            title=f"Discount vs. Margin & Return Rate by {selected_label}",
            labels={
                "Avg_Discount_Pct": "Avg Discount (%)",
                "Margin_Realized_Pct": "Realized Margin (%)",
                "Return_Rate_Pct": "Return Rate (%)",
            },
        )
        fig_ret.update_layout(height=400, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_ret, use_container_width=True)

    st.dataframe(
        seg_df.sort_values("Contribution_Profit_INR", ascending=False).style.format(
            {
                "Orders": "{:,.0f}",
                "Units": "{:,.0f}",
                "Gross_Sales_INR": "₹{:,.0f}",
                "Booked_Net_Sales_INR": "₹{:,.0f}",
                "Realized_Revenue_INR": "₹{:,.0f}",
                "Contribution_Profit_INR": "₹{:,.0f}",
                "Margin_Realized_Pct": "{:.2f}%",
                "Avg_Discount_Pct": "{:.1f}%",
                "Return_Rate_Pct": "{:.1f}%",
                "Late_Delivery_Pct": "{:.1f}%",
                "Avg_Rating": "{:.2f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    col_c, col_d = st.columns(2)
    with col_c:
        ret_only = filtered_df.loc[filtered_df["Is_Returned"]]
        if not ret_only.empty:
            rr_df = (
                ret_only.groupby("Return_Reason_Clean")
                .agg(
                    Returned_Orders=("Order_ID", "count"),
                    Contribution_Loss_INR=("Reconciled_Profit_INR", "sum"),
                )
                .reset_index()
                .sort_values("Returned_Orders", ascending=False)
            )
            fig_rr = px.bar(
                rr_df,
                x="Return_Reason_Clean",
                y="Returned_Orders",
                color="Contribution_Loss_INR",
                color_continuous_scale="Reds_r",
                title="Return Reasons & Associated Contribution Loss",
                labels={
                    "Return_Reason_Clean": "Return Reason",
                    "Returned_Orders": "Returned Orders",
                },
            )
            fig_rr.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
            st.plotly_chart(fig_rr, use_container_width=True)
        else:
            st.info("No returned orders in the current filtered selection.")

    with col_d:
        daily_df = (
            filtered_df.groupby(filtered_df["Order_Date_dt"].dt.date)
            .agg(
                Realized_Revenue=("Realized_Revenue_INR", "sum"),
                Contribution_Profit=("Reconciled_Profit_INR", "sum"),
            )
            .reset_index()
            .rename(columns={"Order_Date_dt": "Order_Date"})
        )
        fig_trend = px.line(
            daily_df,
            x="Order_Date",
            y=["Realized_Revenue", "Contribution_Profit"],
            title="Daily Realized Revenue vs. Contribution Profit",
            labels={"value": "Amount (INR)", "variable": "Metric"},
        )
        fig_trend.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_trend, use_container_width=True)


def _render_whatif_tab(filtered_df: pd.DataFrame, base_kpis: dict[str, float]) -> None:
    """Tab 3: Interactive what-if scenario simulator and sensitivity analysis."""
    st.caption(
        "Adjust operational and pricing levers below to evaluate hypothetical scenarios. "
        "Setting all levers to 0 reproduces the exact historical baseline."
    )

    c_left, c_right = st.columns([1, 2])
    with c_left:
        st.subheader("Decision Levers")
        discount_red = st.slider(
            "Discount Reduction (percentage points)",
            min_value=0.0,
            max_value=25.0,
            value=0.0,
            step=0.5,
        )
        promo_only = st.checkbox(
            "Apply discount reduction to Promotional Campaigns only",
            value=True,
            help="Targets orders in campaigns other than 'No Campaign'.",
        )
        return_red = st.slider(
            "Return Rate Reduction (% relative)",
            min_value=0.0,
            max_value=60.0,
            value=0.0,
            step=1.0,
        )
        unit_cost_red = st.slider(
            "Unit Product Cost Reduction (%)",
            min_value=0.0,
            max_value=20.0,
            value=0.0,
            step=0.5,
        )
        deliv_cost_red = st.slider(
            "Delivery Cost Reduction (%)",
            min_value=0.0,
            max_value=30.0,
            value=0.0,
            step=1.0,
        )
        ret_handle_red = st.slider(
            "Return Handling Cost Reduction (%)",
            min_value=0.0,
            max_value=40.0,
            value=0.0,
            step=1.0,
        )
        elasticity = st.slider(
            "Assumed Demand Elasticity to Price Increase",
            min_value=0.0,
            max_value=1.5,
            value=0.0,
            step=0.1,
            help="0.0 = no volume loss from lower discounts; >0 models unit volume drop when effective price rises.",
        )

    params = ScenarioParams(
        discount_reduction_pp=discount_red,
        return_reduction_pct=return_red,
        unit_cost_reduction_pct=unit_cost_red,
        delivery_cost_reduction_pct=deliv_cost_red,
        return_handling_reduction_pct=ret_handle_red,
        promo_only_discount=promo_only,
        demand_elasticity=elasticity,
    )
    sim = simulate_scenario(filtered_df, params)
    sk = sim["kpis"]

    with c_right:
        st.subheader("Baseline vs. Hypothetical Scenario")
        m1, m2, m3, m4 = st.columns(4)
        m1.metric(
            "Contribution Profit",
            _format_inr(sk["contribution_profit"]),
            f"{sk['contribution_profit'] - base_kpis['contribution_profit']:+,.0f} INR",
        )
        m2.metric(
            "Realized Margin",
            f"{sk['margin_realized_pct']:.2f}%",
            f"{sk['margin_realized_pct'] - base_kpis['margin_realized_pct']:+.2f} pp",
        )
        m3.metric(
            "Realized Revenue",
            _format_inr(sk["realized_revenue"]),
            f"{sk['realized_revenue'] - base_kpis['realized_revenue']:+,.0f} INR",
        )
        m4.metric(
            "Return Rate",
            f"{sk['return_rate_pct']:.2f}%",
            f"{sk['return_rate_pct'] - base_kpis['return_rate_pct']:+.2f} pp",
        )

        comp_df = pd.DataFrame(
            {
                "Metric": [
                    "Realized Revenue",
                    "Product COGS",
                    "Delivery Cost",
                    "Return Handling",
                    "Contribution Profit",
                ],
                "Historical Baseline": [
                    base_kpis["realized_revenue"],
                    base_kpis["product_cost"],
                    base_kpis["delivery_cost"],
                    base_kpis["return_handling_cost"],
                    base_kpis["contribution_profit"],
                ],
                "Hypothetical Scenario": [
                    sk["realized_revenue"],
                    sk["product_cost"],
                    sk["delivery_cost"],
                    sk["return_handling_cost"],
                    sk["contribution_profit"],
                ],
            }
        )
        fig_comp = px.bar(
            comp_df.melt(id_vars="Metric", var_name="State", value_name="INR"),
            x="Metric",
            y="INR",
            color="State",
            barmode="group",
            title="Financial Comparison: Historical Baseline vs. Hypothetical Scenario",
        )
        fig_comp.update_layout(height=360, margin=dict(l=10, r=10, t=40, b=10))
        st.plotly_chart(fig_comp, use_container_width=True)

    st.info(
        "**Scenario Assumptions & Interpretation:** Scenario estimates are directional "
        "simulations based on historical order economics, not guaranteed outcomes or proven causal "
        "effects. Return reduction converts refunded orders at the scenario net price and avoids "
        "associated return handling costs without double-counting."
    )


def _render_goalseek_tab(filtered_df: pd.DataFrame, base_kpis: dict[str, float]) -> None:
    """Tab 4: Goal-seeking solver and prioritized managerial action matrix."""
    st.subheader("Goal-Seeking Solver")
    col_t1, col_t2, col_t3 = st.columns(3)
    with col_t1:
        target_type = st.radio(
            "Target Metric",
            ["Contribution Margin (% of Realized Revenue)", "Contribution Profit (INR)"],
        )
    with col_t2:
        if target_type.startswith("Contribution Margin"):
            target_metric = "margin"
            default_target = round(base_kpis["margin_realized_pct"] + 5.0, 1)
            target_val = st.number_input(
                "Target Margin (%)",
                min_value=0.0,
                max_value=99.9,
                value=min(default_target, 95.0),
                step=0.5,
            )
        else:
            target_metric = "profit"
            default_target = round(base_kpis["contribution_profit"] * 1.25, -3)
            target_val = st.number_input(
                "Target Contribution Profit (INR)",
                value=float(default_target),
                step=100000.0,
            )
    with col_t3:
        gs_promo_only = st.checkbox(
            "Limit discount cuts to Promotional Campaigns",
            value=True,
            key="gs_promo",
        )
        gs_elasticity = st.slider(
            "Assumed Demand Elasticity",
            min_value=0.0,
            max_value=1.5,
            value=0.0,
            step=0.1,
            key="gs_elast",
        )

    with st.expander("Configure Maximum Feasible Intervention Limits", expanded=False):
        b1, b2, b3, b4, b5 = st.columns(5)
        max_disc = b1.number_input("Max Discount Cut (pp)", 0.0, 40.0, 12.0, 1.0)
        max_ret = b2.number_input("Max Return Cut (%)", 0.0, 80.0, 35.0, 5.0)
        max_unit = b3.number_input("Max Unit Cost Cut (%)", 0.0, 30.0, 8.0, 1.0)
        max_deliv = b4.number_input("Max Delivery Cut (%)", 0.0, 40.0, 15.0, 1.0)
        max_reth = b5.number_input("Max Return Handling Cut (%)", 0.0, 50.0, 20.0, 5.0)

    bounds = {
        "discount_reduction_pp": max_disc,
        "return_reduction_pct": max_ret,
        "unit_cost_reduction_pct": max_unit,
        "delivery_cost_reduction_pct": max_deliv,
        "return_handling_reduction_pct": max_reth,
    }
    gs = solve_goal_seek(
        filtered_df,
        target_metric=target_metric,
        target_value=target_val,
        max_bounds=bounds,
        promo_only_discount=gs_promo_only,
        demand_elasticity=gs_elasticity,
    )

    status = gs["status"]
    if status in ("achieved", "already_achieved"):
        st.success(gs["message"])
    elif status == "proven_unattainable":
        st.error(gs["message"])
    else:
        st.warning(gs["message"])

    sol_p: ScenarioParams = gs["params"]
    sol_k = gs["result"]["kpis"]

    r1, r2, r3 = st.columns(3)
    r1.metric(
        "Resulting Contribution Profit",
        _format_inr(sol_k["contribution_profit"]),
        f"{sol_k['contribution_profit'] - base_kpis['contribution_profit']:+,.0f} INR",
    )
    r2.metric(
        "Resulting Realized Margin",
        f"{sol_k['margin_realized_pct']:.2f}%",
        f"{sol_k['margin_realized_pct'] - base_kpis['margin_realized_pct']:+.2f} pp",
    )
    r3.metric(
        "Resulting Return Rate",
        f"{sol_k['return_rate_pct']:.2f}%",
        f"{sol_k['return_rate_pct'] - base_kpis['return_rate_pct']:+.2f} pp",
    )

    plan_df = pd.DataFrame(
        [
            {"Decision Variable": "Discount Reduction (pp)", "Recommended": round(sol_p.discount_reduction_pp, 2), "Max Limit": max_disc},
            {"Decision Variable": "Return Rate Reduction (%)", "Recommended": round(sol_p.return_reduction_pct, 2), "Max Limit": max_ret},
            {"Decision Variable": "Unit Product Cost Reduction (%)", "Recommended": round(sol_p.unit_cost_reduction_pct, 2), "Max Limit": max_unit},
            {"Decision Variable": "Delivery Cost Reduction (%)", "Recommended": round(sol_p.delivery_cost_reduction_pct, 2), "Max Limit": max_deliv},
            {"Decision Variable": "Return Handling Cost Reduction (%)", "Recommended": round(sol_p.return_handling_reduction_pct, 2), "Max Limit": max_reth},
        ]
    )
    st.dataframe(plan_df, use_container_width=True, hide_index=True)

    if gs["single_lever"]:
        st.markdown("**Single-Lever Sufficiency Check**")
        sl_df = pd.DataFrame(gs["single_lever"])
        st.dataframe(
            sl_df.style.format(
                {
                    "Max Bound": "{:.1f}",
                    "Required Level Alone": lambda v: f"{v:.2f}" if pd.notna(v) else "Insufficient",
                    "Metric at Max Bound": "{:,.2f}",
                }
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("Prioritized Management Action Focus")
    camp_sum = compute_group_summary(filtered_df, "Campaign").head(2)
    cat_sum = compute_group_summary(filtered_df, "Category").sort_values(
        "Return_Rate_Pct", ascending=False
    ).head(2)
    st.markdown(
        f"""
1. **Tighten Promotional Discount Guardrails:** Focus first on the lowest-margin campaign(s) ({", ".join(camp_sum["Campaign"].astype(str).tolist())}) where heavy discounting erodes contribution margin.
2. **Target High-Return Categories:** Prioritize root-cause fixes (sizing guides, quality checks, expectation setting) in {", ".join(cat_sum["Category"].astype(str).tolist())} to curb return-driven revenue reversals and handling costs.
3. **Improve On-Time Delivery Execution:** Late orders show higher return rates and lower ratings; stabilizing fulfillment SLAs during peak campaigns protects both margin and customer satisfaction.
        """
    )


def main() -> None:
    st.title("📊 E-Commerce Profitability Decision Support")
    st.warning(
        "**Public Classroom App Notice:** Do not upload confidential, proprietary, or "
        "personally identifiable data. Uploaded files are processed strictly in your "
        "current session memory and are not saved or shared."
    )

    uploaded_file = st.sidebar.file_uploader(
        "Upload Order Dataset (CSV)",
        type=["csv"],
        help="Upload any compatible CSV dataset. Removing or replacing the file clears session results.",
    )

    if uploaded_file is None:
        _clear_upload_state()
        _render_upload_instructions()
        return

    _load_uploaded_csv(uploaded_file)

    if st.session_state.get("upload_error"):
        st.error(st.session_state["upload_error"])
        _render_upload_instructions()
        return

    clean_df: pd.DataFrame = st.session_state["clean_df"]
    quality_report: dict[str, Any] = st.session_state["quality_report"]

    filtered_df = _render_sidebar_filters(clean_df)
    if filtered_df.empty:
        st.warning(
            "No orders match the current sidebar filter selection. "
            "Please broaden your filters to view analytics and scenarios."
        )
        return

    base_kpis = compute_kpis(filtered_df)

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "Executive Overview",
            "Diagnostic Analytics",
            "What-If & Sensitivity",
            "Goal-Seeking & Actions",
        ]
    )
    with tab1:
        _render_overview_tab(filtered_df, base_kpis, quality_report)
    with tab2:
        _render_diagnostics_tab(filtered_df)
    with tab3:
        _render_whatif_tab(filtered_df, base_kpis)
    with tab4:
        _render_goalseek_tab(filtered_df, base_kpis)


if __name__ == "__main__":
    main()
