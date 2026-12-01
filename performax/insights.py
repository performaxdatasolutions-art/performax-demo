"""Rule-based, data-grounded narrative insights (no external API required)."""

from __future__ import annotations

import pandas as pd


def generate_insights(daily: pd.DataFrame, forecast, segments: pd.DataFrame, inventory: pd.DataFrame) -> list[dict[str, str]]:
    last_30 = daily.tail(30)
    prior_30 = daily.iloc[-60:-30]
    revenue_change = (last_30.revenue.sum() / prior_30.revenue.sum() - 1) * 100
    margin = 100 * last_30.profit.sum() / last_30.revenue.sum()
    forecast_change = (forecast.future.forecast.mean() / last_30.revenue.mean() - 1) * 100
    champions = int((segments.segment == "Champions").sum())
    champion_revenue = segments.loc[segments.segment == "Champions", "monetary"].sum() / segments.monetary.sum() * 100
    at_risk_value = segments.loc[segments.segment == "At Risk", "monetary"].sum()
    reorder_count = int((inventory.status == "Reorder now").sum())
    reorder_value = float((inventory.recommended_order * inventory.unit_cost).sum())
    direction = "increased" if revenue_change >= 0 else "decreased"
    forecast_direction = "above" if forecast_change >= 0 else "below"
    return [
        {"title": "Momentum", "level": "positive" if revenue_change >= 0 else "warning", "text": f"Revenue {direction} {abs(revenue_change):.1f}% over the latest 30 days. Current operating margin is {margin:.1f}%."},
        {"title": "Forward view", "level": "info", "text": f"The {forecast.best_model.lower()} model projects average daily revenue {abs(forecast_change):.1f}% {forecast_direction} the latest 30-day average."},
        {"title": "Customer concentration", "level": "info", "text": f"{champions:,} champion customers contribute {champion_revenue:.1f}% of customer revenue. At-risk accounts represent ${at_risk_value:,.0f} in historical value."},
        {"title": "Inventory action", "level": "warning" if reorder_count else "positive", "text": f"{reorder_count} SKUs are at or below their reorder points. The modeled replenishment plan totals approximately ${reorder_value:,.0f}."},
    ]
