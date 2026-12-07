"""Automated unit tests for analytics.py using in-memory synthetic DataFrames."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from analytics import (
    DataValidationError,
    ScenarioParams,
    compute_group_summary,
    compute_kpis,
    compute_management_insights,
    simulate_scenario,
    solve_goal_seek,
    validate_and_clean_df,
)


def _make_sample_df() -> pd.DataFrame:
    """Create a small, mathematically consistent in-memory order dataset."""
    rows = [
        {
            "Order_ID": "T001",
            "Order_Date": "2026-01-05",
            "Order_Hour": 14,
            "City": "Bangalore",
            "Category": "Apparel",
            "Product": "Jacket",
            "Sales_Channel": "App",
            "Campaign": "Winter Blast",
            "Units": 2,
            "List_Price_INR": 1000.0,
            "Discount_Pct": 20.0,
            "Gross_Sales_INR": 2000.0,
            "Net_Sales_INR": 1600.0,
            "Unit_Cost_INR": 500.0,
            "Delivery_Cost_INR": 80.0,
            "Return_Handling_Cost_INR": 0.0,
            "Delivery_Distance_km": 5.0,
            "Promised_Delivery_Hours": 24,
            "Actual_Delivery_Hours": 20.0,
            "Returned": "No",
            "Return_Reason": np.nan,
            "Customer_Rating": 4.5,
            "Contribution_Profit_INR": 520.0,  # 1600 - 1000 - 80
        },
        {
            "Order_ID": "T002",
            "Order_Date": "2026-01-06",
            "Order_Hour": 19,
            "City": "Bengaluru",
            "Category": "Apparel",
            "Product": "Jacket",
            "Sales_Channel": "Marketplace",
            "Campaign": "Winter Blast",
            "Units": 1,
            "List_Price_INR": 1000.0,
            "Discount_Pct": 30.0,
            "Gross_Sales_INR": 1000.0,
            "Net_Sales_INR": 700.0,
            "Unit_Cost_INR": 500.0,
            "Delivery_Cost_INR": 80.0,
            "Return_Handling_Cost_INR": 120.0,
            "Delivery_Distance_km": 7.0,
            "Promised_Delivery_Hours": 24,
            "Actual_Delivery_Hours": 32.0,
            "Returned": "Yes",
            "Return_Reason": "Size/Fit",
            "Customer_Rating": 2.0,
            "Contribution_Profit_INR": -700.0,  # 0 - 500 - 80 - 120
        },
        {
            "Order_ID": "T003",
            "Order_Date": "2026-01-07",
            "Order_Hour": 11,
            "City": "Jaipur",
            "Category": "Decor",
            "Product": "Lamp",
            "Sales_Channel": "Website",
            "Campaign": "No Campaign",
            "Units": 1,
            "List_Price_INR": 2000.0,
            "Discount_Pct": 0.0,
            "Gross_Sales_INR": 2000.0,
            "Net_Sales_INR": 2000.0,
            "Unit_Cost_INR": 900.0,
            "Delivery_Cost_INR": 100.0,
            "Return_Handling_Cost_INR": 0.0,
            "Delivery_Distance_km": 4.0,
            "Promised_Delivery_Hours": 36,
            "Actual_Delivery_Hours": 30.0,
            "Returned": "No",
            "Return_Reason": np.nan,
            "Customer_Rating": np.nan,
            "Contribution_Profit_INR": 1000.0,  # 2000 - 900 - 100
        },
    ]
    return pd.DataFrame(rows)


def test_validation_rejects_empty_and_missing_columns() -> None:
    with pytest.raises(DataValidationError, match="no data rows"):
        validate_and_clean_df(pd.DataFrame())

    df_missing = _make_sample_df().drop(columns=["Units"])
    with pytest.raises(DataValidationError, match="Units"):
        validate_and_clean_df(df_missing)


def test_cleaning_normalizes_city_and_reconciles_profit() -> None:
    clean_df, report = validate_and_clean_df(_make_sample_df())
    assert report["city_aliases_normalized"] == 1
    assert set(clean_df["City_Clean"]) == {"Bengaluru", "Jaipur"}
    assert report["max_profit_reconciliation_diff"] == pytest.approx(0.0, abs=1e-9)

    kpis = compute_kpis(clean_df)
    assert kpis["orders"] == 3
    assert kpis["gross_sales"] == pytest.approx(5000.0)
    assert kpis["booked_net_sales"] == pytest.approx(4300.0)
    assert kpis["realized_revenue"] == pytest.approx(3600.0)
    assert kpis["contribution_profit"] == pytest.approx(820.0)
    assert kpis["margin_realized_pct"] == pytest.approx((820.0 / 3600.0) * 100.0)
    assert kpis["return_rate_pct"] == pytest.approx((1 / 3) * 100.0)


def test_zero_change_scenario_reproduces_exact_baseline() -> None:
    clean_df, _ = validate_and_clean_df(_make_sample_df())
    base = compute_kpis(clean_df)
    sim = simulate_scenario(clean_df, ScenarioParams())["kpis"]
    for key in [
        "gross_sales",
        "booked_net_sales",
        "realized_revenue",
        "product_cost",
        "delivery_cost",
        "return_handling_cost",
        "contribution_profit",
        "margin_realized_pct",
        "return_rate_pct",
    ]:
        assert sim[key] == pytest.approx(base[key], rel=1e-9, abs=1e-9)


def test_dynamic_insights_reflect_modified_dataset() -> None:
    clean_df, _ = validate_and_clean_df(_make_sample_df())
    insights = " ".join(compute_management_insights(clean_df))
    assert "Winter Blast" in insights
    assert "Apparel" in insights
    assert "MegaFest" not in insights


def test_goal_seek_states() -> None:
    clean_df, _ = validate_and_clean_df(_make_sample_df())
    base = compute_kpis(clean_df)
    bounds = {
        "discount_reduction_pp": 15.0,
        "return_reduction_pct": 50.0,
        "unit_cost_reduction_pct": 10.0,
        "delivery_cost_reduction_pct": 10.0,
        "return_handling_reduction_pct": 20.0,
    }

    # Already achieved
    res_already = solve_goal_seek(clean_df, "profit", base["contribution_profit"] - 10, bounds)
    assert res_already["status"] == "already_achieved"

    # Achievable
    res_ok = solve_goal_seek(clean_df, "profit", base["contribution_profit"] + 300, bounds)
    assert res_ok["status"] == "achieved"
    assert res_ok["result"]["kpis"]["contribution_profit"] >= base["contribution_profit"] + 300 - 1e-4

    # Proven unattainable (profit far above max bounds)
    res_unatt = solve_goal_seek(clean_df, "profit", 1_000_000.0, bounds)
    assert res_unatt["status"] == "proven_unattainable"

    # Proven unattainable (margin >= 100%)
    res_m100 = solve_goal_seek(clean_df, "margin", 100.0, bounds)
    assert res_m100["status"] == "proven_unattainable"


def test_empty_filtered_df_handled_cleanly() -> None:
    clean_df, _ = validate_and_clean_df(_make_sample_df())
    empty_df = clean_df.iloc[0:0]
    assert compute_kpis(empty_df)["orders"] == 0
    assert compute_group_summary(empty_df, "Campaign").empty
    assert simulate_scenario(empty_df, ScenarioParams())["kpis"]["orders"] == 0
