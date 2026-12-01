"""Modeling, segmentation, inventory, optimization, and ETL logic."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_daily_financials(orders: pd.DataFrame) -> pd.DataFrame:
    daily = orders.groupby("order_date", as_index=False).agg(
        revenue=("revenue", "sum"), cogs=("cogs", "sum"), orders=("order_id", "nunique")
    )
    full_dates = pd.DataFrame({"date": pd.date_range(daily.order_date.min(), daily.order_date.max())})
    daily = full_dates.merge(daily.rename(columns={"order_date": "date"}), on="date", how="left").fillna(0)
    index = np.arange(len(daily))
    daily["marketing"] = 310 + 0.024 * daily["revenue"] + 24 * np.sin(2 * np.pi * index / 30)
    daily["labor"] = 780 + 15 * daily["orders"]
    daily["overhead"] = 440 + 18 * np.cos(2 * np.pi * index / 365.25)
    daily["profit"] = daily["revenue"] - daily["cogs"] - daily["marketing"] - daily["labor"] - daily["overhead"]
    return daily


FEATURES = ["trend", "dow_sin", "dow_cos", "month_sin", "month_cos", "lag_1", "lag_7", "lag_14", "lag_28", "roll_7", "roll_28"]


def _feature_frame(series: pd.Series) -> pd.DataFrame:
    idx = series.index
    frame = pd.DataFrame(index=idx)
    frame["trend"] = np.arange(len(series))
    frame["dow_sin"] = np.sin(2 * np.pi * idx.dayofweek / 7)
    frame["dow_cos"] = np.cos(2 * np.pi * idx.dayofweek / 7)
    frame["month_sin"] = np.sin(2 * np.pi * idx.month / 12)
    frame["month_cos"] = np.cos(2 * np.pi * idx.month / 12)
    for lag in (1, 7, 14, 28):
        frame[f"lag_{lag}"] = series.shift(lag)
    frame["roll_7"] = series.shift(1).rolling(7).mean()
    frame["roll_28"] = series.shift(1).rolling(28).mean()
    frame["target"] = series
    return frame.dropna()


def _future_row(history: pd.Series, future_date: pd.Timestamp, trend: int) -> pd.DataFrame:
    return pd.DataFrame(
        [{
            "trend": trend,
            "dow_sin": np.sin(2 * np.pi * future_date.dayofweek / 7),
            "dow_cos": np.cos(2 * np.pi * future_date.dayofweek / 7),
            "month_sin": np.sin(2 * np.pi * future_date.month / 12),
            "month_cos": np.cos(2 * np.pi * future_date.month / 12),
            "lag_1": history.iloc[-1],
            "lag_7": history.iloc[-7],
            "lag_14": history.iloc[-14],
            "lag_28": history.iloc[-28],
            "roll_7": history.iloc[-7:].mean(),
            "roll_28": history.iloc[-28:].mean(),
        }],
        columns=FEATURES,
    )


@dataclass
class ForecastResult:
    metrics: pd.DataFrame
    holdout: pd.DataFrame
    future: pd.DataFrame
    best_model: str
    train_end: pd.Timestamp


def fit_forecasting_models(daily: pd.DataFrame, holdout_days: int = 90, horizon: int = 30) -> ForecastResult:
    series = daily.set_index("date")["revenue"].asfreq("D").fillna(0)
    features = _feature_frame(series)
    if holdout_days < 14 or holdout_days >= len(features) // 2:
        raise ValueError("holdout_days must leave enough observations for training")
    train, test = features.iloc[:-holdout_days], features.iloc[-holdout_days:]
    models = {
        "Ridge regression": make_pipeline(StandardScaler(), Ridge(alpha=8.0)),
        "Random forest": RandomForestRegressor(
            n_estimators=120, max_depth=9, min_samples_leaf=3, random_state=42, n_jobs=-1
        ),
    }
    holdout = pd.DataFrame({"date": test.index, "Actual": test.target.to_numpy()})
    rows: list[dict[str, float | str]] = []
    for name, model in models.items():
        model.fit(train[FEATURES], train.target)
        pred = model.predict(test[FEATURES])
        holdout[name] = pred
        rows.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(test.target, pred),
                "RMSE": mean_squared_error(test.target, pred) ** 0.5,
                "R²": r2_score(test.target, pred),
                "MAPE": np.mean(np.abs((test.target.to_numpy() - pred) / np.maximum(test.target.to_numpy(), 1))) * 100,
            }
        )
    seasonal = series.shift(7).reindex(test.index).to_numpy()
    holdout["Seasonal naive"] = seasonal
    rows.append(
        {
            "Model": "Seasonal naive",
            "MAE": mean_absolute_error(test.target, seasonal),
            "RMSE": mean_squared_error(test.target, seasonal) ** 0.5,
            "R²": r2_score(test.target, seasonal),
            "MAPE": np.mean(np.abs((test.target.to_numpy() - seasonal) / np.maximum(test.target.to_numpy(), 1))) * 100,
        }
    )
    metrics = pd.DataFrame(rows).sort_values("RMSE", ignore_index=True)
    fitted_names = [name for name in models if name in metrics.iloc[: len(metrics)].Model.values]
    best_name = min(fitted_names, key=lambda name: float(metrics.loc[metrics.Model == name, "RMSE"].iloc[0]))
    best_model = models[best_name]
    best_model.fit(features[FEATURES], features.target)

    history = series.copy()
    future_rows = []
    for step in range(1, horizon + 1):
        date = pd.Timestamp(history.index[-1]) + pd.offsets.Day(1)
        row = _future_row(history, date, len(history))
        prediction = max(float(best_model.predict(row)[0]), 0.0)
        recent_error = float(metrics.loc[metrics.Model == best_name, "RMSE"].iloc[0])
        future_rows.append(
            {"date": date, "forecast": prediction, "lower": max(0, prediction - 1.28 * recent_error), "upper": prediction + 1.28 * recent_error}
        )
        history.loc[date] = prediction

    return ForecastResult(
        metrics=metrics,
        holdout=holdout,
        future=pd.DataFrame(future_rows),
        best_model=best_name,
        train_end=train.index[-1],
    )


def segment_customers(orders: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    snapshot = pd.Timestamp(orders.order_date.max()) + pd.offsets.Day(1)
    rfm = orders.groupby("customer_id").agg(
        last_order=("order_date", "max"), frequency=("order_id", "nunique"), monetary=("revenue", "sum")
    )
    rfm["recency"] = (snapshot - rfm.last_order).dt.days
    rfm = rfm.reset_index()
    scaled = StandardScaler().fit_transform(np.log1p(rfm[["recency", "frequency", "monetary"]]))
    rfm["cluster"] = KMeans(n_clusters=4, random_state=42, n_init=20).fit_predict(scaled)
    summary = rfm.groupby("cluster").agg(recency=("recency", "mean"), frequency=("frequency", "mean"), monetary=("monetary", "mean"))
    summary["score"] = summary.monetary.rank() + summary.frequency.rank() - summary.recency.rank()
    ordered = summary.sort_values("score", ascending=False).index.tolist()
    labels = ["Champions", "Loyal Growth", "Occasional", "At Risk"]
    mapping = dict(zip(ordered, labels))
    rfm["segment"] = rfm.cluster.map(mapping)
    return rfm.merge(customers, on="customer_id", how="left")


def inventory_recommendations(orders: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    recent_start = pd.Timestamp(orders.order_date.max()) - pd.offsets.Day(89)
    recent = orders.loc[orders.order_date >= recent_start]
    demand = recent.groupby(["product_id", "order_date"], as_index=False).units.sum()
    stats = demand.groupby("product_id").units.agg(["mean", "std"]).fillna(0).rename(columns={"mean": "avg_daily_demand", "std": "demand_std"})
    result = products.merge(stats, on="product_id", how="left").fillna({"avg_daily_demand": 0, "demand_std": 0})
    result["reorder_point"] = np.ceil(result.avg_daily_demand * result.lead_time_days + 1.65 * result.demand_std * np.sqrt(result.lead_time_days))
    result["recommended_order"] = np.maximum(
        0,
        np.ceil(result.avg_daily_demand * (result.lead_time_days + 21) + 1.65 * result.demand_std * np.sqrt(result.lead_time_days) - result.stock_on_hand),
    ).astype(int)
    result["days_of_supply"] = result.stock_on_hand / result.avg_daily_demand.replace(0, np.nan)
    result["status"] = np.select(
        [result.stock_on_hand <= result.reorder_point, result.days_of_supply < 30],
        ["Reorder now", "Monitor"],
        default="Healthy",
    )
    result["inventory_value"] = result.stock_on_hand * result.unit_cost
    return result.sort_values(["status", "recommended_order"], ascending=[True, False], ignore_index=True)


def simulate_profit(baseline_revenue: float, baseline_profit: float, price_pct: float, marketing_pct: float, staffing_pct: float, expense_pct: float) -> dict[str, float]:
    price = price_pct / 100
    marketing = marketing_pct / 100
    staffing = staffing_pct / 100
    expense = expense_pct / 100
    volume_factor = max(0.35, 1 - 1.35 * price + 0.32 * marketing + 0.12 * staffing)
    projected_revenue = baseline_revenue * (1 + price) * volume_factor
    variable_margin = 0.43
    baseline_fixed = baseline_revenue * variable_margin - baseline_profit
    projected_profit = projected_revenue * variable_margin - baseline_fixed * (1 + 0.24 * marketing + 0.38 * staffing - expense)
    return {
        "revenue": projected_revenue,
        "profit": projected_profit,
        "margin": 100 * projected_profit / max(projected_revenue, 1),
        "revenue_change": projected_revenue - baseline_revenue,
        "profit_change": projected_profit - baseline_profit,
    }


def clean_and_load(raw_orders: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    before = len(raw_orders)
    duplicate_count = int(raw_orders.duplicated("order_id").sum())
    null_count = int(raw_orders.customer_id.isna().sum())
    invalid_count = int((raw_orders.units <= 0).sum())
    clean = raw_orders.drop_duplicates("order_id").copy()
    clean = clean.loc[clean.units > 0].copy()
    clean["customer_id"] = clean.customer_id.fillna("UNKNOWN")
    clean["order_date"] = pd.to_datetime(clean.order_date, errors="coerce")
    clean = clean.dropna(subset=["order_date", "revenue", "product_id"])
    report = pd.DataFrame(
        {
            "Quality check": ["Duplicate order IDs", "Missing customer IDs", "Invalid unit quantities", "Rows loaded"],
            "Detected": [duplicate_count, null_count, invalid_count, len(clean)],
            "Action": ["Removed", "Standardized as UNKNOWN", "Rejected", f"{before - len(clean)} rows excluded"],
        }
    )
    with sqlite3.connect(":memory:") as connection:
        clean.to_sql("fact_orders", connection, index=False, if_exists="replace")
        query = """
            SELECT channel, COUNT(DISTINCT order_id) AS orders,
                   ROUND(SUM(revenue), 2) AS revenue,
                   ROUND(AVG(revenue), 2) AS avg_order_value
            FROM fact_orders GROUP BY channel ORDER BY revenue DESC
        """
        sql_result = pd.read_sql_query(query, connection)
    return clean, report, sql_result
