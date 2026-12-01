import numpy as np

from performax.analytics import (
    build_daily_financials,
    clean_and_load,
    fit_forecasting_models,
    inventory_recommendations,
    segment_customers,
    simulate_profit,
)
from performax.data import generate_demo_data


def test_data_is_deterministic_and_synthetic():
    first = generate_demo_data(42)
    second = generate_demo_data(42)
    assert first["orders"].equals(second["orders"])
    assert len(first["orders"]) == 17_500
    assert first["orders"].order_id.is_unique


def test_forecast_models_use_holdout_and_return_future():
    data = generate_demo_data()
    daily = build_daily_financials(data["orders"])
    result = fit_forecasting_models(daily, holdout_days=60, horizon=14)
    assert len(result.holdout) == 60
    assert len(result.future) == 14
    assert result.train_end < result.holdout.date.min()
    assert result.best_model in {"Ridge regression", "Random forest"}
    assert np.isfinite(result.metrics[["MAE", "RMSE", "R²", "MAPE"]].to_numpy()).all()
    assert (result.future.forecast >= 0).all()


def test_customer_and_inventory_outputs_are_actionable():
    data = generate_demo_data()
    segments = segment_customers(data["orders"], data["customers"])
    inventory = inventory_recommendations(data["orders"], data["products"])
    assert segments.segment.nunique() == 4
    assert set(segments.segment) == {"Champions", "Loyal Growth", "Occasional", "At Risk"}
    assert set(inventory.status).issubset({"Healthy", "Monitor", "Reorder now"})
    assert (inventory.recommended_order >= 0).all()


def test_etl_removes_duplicates_and_invalid_units():
    data = generate_demo_data()
    clean, report, sql_result = clean_and_load(data["raw_orders"])
    assert clean.order_id.is_unique
    assert (clean.units > 0).all()
    assert clean.customer_id.isna().sum() == 0
    assert report.Detected.sum() > 0
    assert set(sql_result.channel) == {"Direct", "Web", "Partner"}


def test_optimization_baseline_is_identity():
    output = simulate_profit(1_000_000, 140_000, 0, 0, 0, 0)
    assert output["revenue"] == 1_000_000
    assert round(output["profit"], 6) == 140_000
