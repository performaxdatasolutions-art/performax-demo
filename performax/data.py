"""Deterministic synthetic business data used by the public demo."""

from __future__ import annotations

import numpy as np
import pandas as pd


END_DATE = pd.Timestamp("2026-11-30")


def generate_demo_data(seed: int = 42) -> dict[str, pd.DataFrame]:
    """Create a realistic, reproducible retail/distribution data set.

    Every record is synthetic. The fixed seed and snapshot date make model
    results stable across reruns and deployments.
    """
    rng = np.random.default_rng(seed)
    dates = pd.date_range(end=END_DATE, periods=730, freq="D")

    customer_count = 620
    regions = np.array(["South", "Midwest", "Northeast", "West"])
    customer_ids = np.array([f"C{i:04d}" for i in range(1, customer_count + 1)])
    customers = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "customer_name": [f"Customer {i:04d}" for i in range(1, customer_count + 1)],
            "region": rng.choice(regions, customer_count, p=[0.36, 0.24, 0.22, 0.18]),
            "business_type": rng.choice(
                ["Retail", "Professional Services", "Hospitality", "Healthcare", "Construction"],
                customer_count,
                p=[0.30, 0.20, 0.18, 0.17, 0.15],
            ),
            "joined_date": dates[0] - pd.to_timedelta(rng.integers(30, 900, customer_count), unit="D"),
        }
    )

    categories = ["Operations", "Technology", "Office", "Safety", "Facilities"]
    product_count = 72
    product_ids = np.array([f"SKU-{i:03d}" for i in range(1, product_count + 1)])
    category = rng.choice(categories, product_count, p=[0.24, 0.20, 0.23, 0.17, 0.16])
    unit_price = np.round(rng.lognormal(mean=4.15, sigma=0.55, size=product_count), 2)
    margin = rng.uniform(0.28, 0.52, product_count)
    products = pd.DataFrame(
        {
            "product_id": product_ids,
            "product_name": [f"{cat} Solution {i:02d}" for i, cat in enumerate(category, 1)],
            "category": category,
            "unit_price": unit_price,
            "unit_cost": np.round(unit_price * (1 - margin), 2),
            "lead_time_days": rng.integers(4, 22, product_count),
            "stock_on_hand": rng.integers(12, 240, product_count),
        }
    )

    day_number = np.arange(len(dates))
    demand_weight = (
        1.0
        + 0.0009 * day_number
        + 0.15 * np.sin(2 * np.pi * day_number / 7)
        + 0.11 * np.sin(2 * np.pi * day_number / 365.25)
        + 0.28 * ((dates.month == 11) | (dates.month == 12)).astype(float)
    )
    demand_weight = np.maximum(demand_weight, 0.2)
    n_orders = 17_500
    order_dates = rng.choice(dates.to_numpy(), size=n_orders, p=demand_weight / demand_weight.sum())

    customer_weight = rng.pareto(2.2, customer_count) + 0.25
    customer_weight /= customer_weight.sum()
    product_weight = rng.lognormal(0, 0.7, product_count)
    product_weight /= product_weight.sum()
    chosen_customers = rng.choice(customer_ids, n_orders, p=customer_weight)
    chosen_products = rng.choice(product_ids, n_orders, p=product_weight)
    product_lookup = products.set_index("product_id")
    base_prices = product_lookup.loc[chosen_products, "unit_price"].to_numpy()
    base_costs = product_lookup.loc[chosen_products, "unit_cost"].to_numpy()
    units = np.clip(rng.poisson(2.2, n_orders) + 1, 1, 12)
    discount = rng.choice([0.0, 0.05, 0.10, 0.15], n_orders, p=[0.54, 0.27, 0.15, 0.04])
    channels = rng.choice(["Direct", "Web", "Partner"], n_orders, p=[0.46, 0.38, 0.16])

    orders = pd.DataFrame(
        {
            "order_id": [f"ORD-{i:06d}" for i in range(1, n_orders + 1)],
            "order_date": pd.to_datetime(order_dates),
            "customer_id": chosen_customers,
            "product_id": chosen_products,
            "channel": channels,
            "units": units,
            "discount": discount,
            "revenue": np.round(base_prices * units * (1 - discount), 2),
            "cogs": np.round(base_costs * units, 2),
        }
    ).sort_values("order_date", ignore_index=True)

    # A deliberately imperfect source extract for the ETL demonstration.
    raw_orders = orders.copy()
    raw_orders.loc[raw_orders.index[::487], "customer_id"] = None
    raw_orders.loc[raw_orders.index[::613], "units"] *= -1
    raw_orders = pd.concat([raw_orders, raw_orders.iloc[[18, 173, 944]]], ignore_index=True)

    return {
        "orders": orders,
        "raw_orders": raw_orders,
        "customers": customers,
        "products": products,
    }
