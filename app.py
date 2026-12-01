"""Performax Data Solutions interactive analytics demonstration."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from performax.analytics import (
    build_daily_financials,
    clean_and_load,
    fit_forecasting_models,
    inventory_recommendations,
    segment_customers,
    simulate_profit,
)
from performax.data import generate_demo_data
from performax.insights import generate_insights


st.set_page_config(page_title="Performax Analytics Demo", page_icon="📈", layout="wide", initial_sidebar_state="expanded")

NAVY, CYAN, ORANGE, PALE = "#081B33", "#21C4D6", "#FF9D3D", "#F4F7FA"
st.markdown(
    f"""
    <style>
    .stApp {{ background: {PALE}; color: {NAVY}; }}
    [data-testid="stSidebar"] {{ background: {NAVY}; }}
    [data-testid="stSidebar"] * {{ color: white; }}
    [data-testid="stMetric"] {{ background:white; border:1px solid #DCE5ED; border-radius:12px; padding:16px; box-shadow:0 4px 14px rgba(8,27,51,.05); }}
    .hero {{ background:linear-gradient(120deg,{NAVY},#123D63); color:white; padding:25px 30px; border-radius:16px; margin-bottom:18px; }}
    .hero .eyebrow {{ color:{CYAN}; font-weight:700; letter-spacing:.11em; font-size:.78rem; }}
    .hero h1 {{ margin:.25rem 0; font-size:2.1rem; }}
    .hero p {{ color:#DCE8F2; margin:0; max-width:850px; }}
    .section-label {{ color:{CYAN}; font-weight:800; letter-spacing:.09em; font-size:.75rem; margin-bottom:-8px; }}
    .insight {{ background:white; border-left:5px solid {CYAN}; padding:17px 19px; border-radius:10px; margin:10px 0; box-shadow:0 3px 12px rgba(8,27,51,.05); }}
    .insight.warning {{ border-color:{ORANGE}; }} .insight.positive {{ border-color:#2CB67D; }}
    .small-note {{ color:#607285; font-size:.86rem; }}
    div[data-testid="stDataFrame"] {{ border-radius:10px; overflow:hidden; }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def load_data():
    data = generate_demo_data()
    daily = build_daily_financials(data["orders"])
    return data, daily


@st.cache_resource(show_spinner="Training forecasting models…")
def load_models(_daily):
    return fit_forecasting_models(_daily)


@st.cache_data(show_spinner=False)
def load_customer_segments(orders, customers):
    return segment_customers(orders, customers)


@st.cache_data(show_spinner=False)
def load_inventory(orders, products):
    return inventory_recommendations(orders, products)


data, daily = load_data()
forecast = load_models(daily)
segments = load_customer_segments(data["orders"], data["customers"])
inventory = load_inventory(data["orders"], data["products"])

with st.sidebar:
    st.markdown("## PERFORMAX")
    st.caption("DATA SOLUTIONS")
    st.markdown("---")
    page = st.radio(
        "Explore the demo",
        ["Executive Dashboard", "Forecasting", "Customer Intelligence", "Inventory", "Optimization", "ETL & Data Management", "Automated Insights"],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.caption("PUBLIC DEMONSTRATION")
    st.caption("100% synthetic data · No client information · No paid APIs")

st.markdown(
    """<div class="hero"><div class="eyebrow">PERFORMAX DATA SOLUTIONS</div>
    <h1>From business data to confident decisions.</h1>
    <p>Explore a live analytics environment powered by reproducible synthetic data, fitted machine-learning models, and transparent business logic.</p></div>""",
    unsafe_allow_html=True,
)

plot_template = "plotly_white"
chart_config = {"displayModeBar": False, "responsive": True}

if page == "Executive Dashboard":
    st.markdown('<div class="section-label">BUSINESS OVERVIEW</div>', unsafe_allow_html=True)
    st.subheader("Executive dashboard")
    window = st.selectbox("Reporting period", ["Last 90 days", "Last 180 days", "Last 365 days", "All data"], index=2)
    days = {"Last 90 days": 90, "Last 180 days": 180, "Last 365 days": 365, "All data": len(daily)}[window]
    view = daily.tail(days)
    previous = daily.iloc[max(0, len(daily) - 2 * days): len(daily) - days]
    revenue, profit, orders = view.revenue.sum(), view.profit.sum(), int(view.orders.sum())
    rev_delta = (revenue / previous.revenue.sum() - 1) * 100 if len(previous) else 0
    a, b, c, d = st.columns(4)
    a.metric("Revenue", f"${revenue / 1_000_000:.2f}M" if revenue >= 1_000_000 else f"${revenue:,.0f}", f"{rev_delta:+.1f}% vs prior period")
    prior_profit = previous.profit.sum() if len(previous) else 0
    b.metric("Operating profit", f"${profit:,.0f}", f"${profit - prior_profit:+,.0f} vs prior period")
    c.metric("Profit margin", f"{100 * profit / revenue:.1f}%")
    c2 = data["orders"].loc[data["orders"].order_date >= view.date.min()]
    d.metric("Average order value", f"${c2.revenue.mean():,.0f}", f"{orders:,} orders")
    monthly = view.set_index("date")[["revenue", "profit"]].resample("MS").sum().reset_index()
    left, right = st.columns([1.75, 1])
    with left:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=monthly.date, y=monthly.revenue, name="Revenue", line=dict(color=CYAN, width=3), fill="tozeroy", fillcolor="rgba(33,196,214,.12)"))
        fig.add_trace(go.Scatter(x=monthly.date, y=monthly.profit, name="Profit", line=dict(color=ORANGE, width=3)))
        fig.update_layout(template=plot_template, title="Monthly performance", hovermode="x unified", yaxis_tickprefix="$", legend_orientation="h")
        st.plotly_chart(fig, width="stretch", config=chart_config)
    with right:
        channel = c2.groupby("channel", as_index=False).revenue.sum()
        fig = px.pie(channel, values="revenue", names="channel", hole=.62, title="Revenue by channel", color_discrete_sequence=[CYAN, NAVY, ORANGE])
        fig.update_layout(template=plot_template, showlegend=True)
        st.plotly_chart(fig, width="stretch", config=chart_config)

elif page == "Forecasting":
    st.markdown('<div class="section-label">PREDICTIVE MODELING</div>', unsafe_allow_html=True)
    st.subheader("Revenue forecasting with honest holdout evaluation")
    st.caption(f"Models train only on observations through {forecast.train_end:%B %d, %Y}; the final 90 days are held out for evaluation. Best fitted model: {forecast.best_model}.")
    metrics = forecast.metrics.copy()
    st.dataframe(metrics.style.format({"MAE": "${:,.0f}", "RMSE": "${:,.0f}", "R²": "{:.3f}", "MAPE": "{:.1f}%"}), width="stretch", hide_index=True)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=forecast.holdout.date, y=forecast.holdout.Actual, name="Actual", line=dict(color=NAVY, width=3)))
    for name, color in [("Ridge regression", CYAN), ("Random forest", ORANGE), ("Seasonal naive", "#8FA3B7")]:
        fig.add_trace(go.Scatter(x=forecast.holdout.date, y=forecast.holdout[name], name=name, line=dict(color=color, width=2)))
    fig.update_layout(template=plot_template, title="90-day out-of-sample predictions", yaxis_tickprefix="$", hovermode="x unified", legend_orientation="h")
    st.plotly_chart(fig, width="stretch", config=chart_config)
    hist = daily.tail(120)
    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=hist.date, y=hist.revenue, name="Actual revenue", line=dict(color=NAVY, width=2)))
    fig2.add_trace(go.Scatter(x=forecast.future.date, y=forecast.future.forecast, name="30-day forecast", line=dict(color=CYAN, width=3)))
    fig2.add_trace(go.Scatter(x=pd.concat([forecast.future.date, forecast.future.date[::-1]]), y=pd.concat([forecast.future.upper, forecast.future.lower[::-1]]), fill="toself", fillcolor="rgba(33,196,214,.15)", line=dict(color="rgba(255,255,255,0)"), name="80% indicative interval"))
    fig2.update_layout(template=plot_template, title="Forward forecast", yaxis_tickprefix="$", hovermode="x unified", legend_orientation="h")
    st.plotly_chart(fig2, width="stretch", config=chart_config)
    st.info("Why this matters: the seasonal-naive baseline shows whether a fitted model adds value. Metrics are calculated only on unseen holdout data; no test observations are used to fit the models.")

elif page == "Customer Intelligence":
    st.markdown('<div class="section-label">CUSTOMER ANALYTICS</div>', unsafe_allow_html=True)
    st.subheader("Behavior-based customer segmentation")
    summary = segments.groupby("segment", as_index=False).agg(Customers=("customer_id", "nunique"), Revenue=("monetary", "sum"), Orders=("frequency", "sum"), Avg_recency=("recency", "mean"))
    a, b, c = st.columns(3)
    a.metric("Active customers", f"{segments.customer_id.nunique():,}")
    b.metric("Champion value", f"${segments.loc[segments.segment == 'Champions', 'monetary'].sum():,.0f}")
    c.metric("At-risk accounts", f"{(segments.segment == 'At Risk').sum():,}")
    left, right = st.columns([1.5, 1])
    with left:
        fig = px.scatter(segments, x="frequency", y="monetary", color="segment", size="monetary", hover_data=["customer_name", "region", "recency"], log_x=True, color_discrete_sequence=[CYAN, NAVY, ORANGE, "#8FA3B7"], title="Customer value and purchase frequency")
        fig.update_layout(template=plot_template, yaxis_tickprefix="$", legend_title="Segment")
        st.plotly_chart(fig, width="stretch", config=chart_config)
    with right:
        fig = px.bar(summary.sort_values("Revenue"), x="Revenue", y="segment", orientation="h", color="segment", title="Revenue by segment", color_discrete_sequence=[NAVY, CYAN, ORANGE, "#8FA3B7"])
        fig.update_layout(template=plot_template, xaxis_tickprefix="$", showlegend=False)
        st.plotly_chart(fig, width="stretch", config=chart_config)
    st.dataframe(summary.style.format({"Revenue": "${:,.0f}", "Avg_recency": "{:.1f} days"}), width="stretch", hide_index=True)

elif page == "Inventory":
    st.markdown('<div class="section-label">INVENTORY MANAGEMENT</div>', unsafe_allow_html=True)
    st.subheader("Demand-driven replenishment recommendations")
    reorder = inventory[inventory.status == "Reorder now"]
    a, b, c, d = st.columns(4)
    a.metric("Inventory value", f"${inventory.inventory_value.sum():,.0f}")
    b.metric("SKUs to reorder", f"{len(reorder)}")
    c.metric("Suggested units", f"{inventory.recommended_order.sum():,.0f}")
    d.metric("Replenishment cost", f"${(inventory.recommended_order * inventory.unit_cost).sum():,.0f}")
    top = inventory.nlargest(15, "recommended_order").sort_values("recommended_order")
    fig = px.bar(top, x="recommended_order", y="product_name", orientation="h", color="status", title="Highest-priority replenishment actions", color_discrete_map={"Reorder now": ORANGE, "Monitor": CYAN, "Healthy": "#2CB67D"})
    fig.update_layout(template=plot_template, xaxis_title="Recommended order quantity", yaxis_title="")
    st.plotly_chart(fig, width="stretch", config=chart_config)
    cols = ["product_id", "product_name", "category", "stock_on_hand", "avg_daily_demand", "reorder_point", "recommended_order", "days_of_supply", "status"]
    st.dataframe(inventory[cols].style.format({"avg_daily_demand": "{:.1f}", "reorder_point": "{:.0f}", "days_of_supply": "{:.1f}"}), width="stretch", hide_index=True)
    st.caption("Reorder points combine recent daily demand, observed variability, supplier lead time, and a 95% service-level safety stock assumption.")

elif page == "Optimization":
    st.markdown('<div class="section-label">BUSINESS OPTIMIZATION</div>', unsafe_allow_html=True)
    st.subheader("Interactive profit scenario planner")
    st.caption("Adjust business levers to explore modeled tradeoffs. This is a transparent scenario model, not a promise of future results.")
    controls, results = st.columns([1, 1.7])
    baseline = daily.tail(90)
    base_revenue, base_profit = baseline.revenue.sum(), baseline.profit.sum()
    with controls:
        price = st.slider("Price change", -10, 15, 2, format="%d%%")
        marketing = st.slider("Marketing investment", -20, 40, 5, format="%d%%")
        staffing = st.slider("Staffing / capacity", -15, 25, 3, format="%d%%")
        expense = st.slider("Fixed-expense efficiency", 0, 15, 4, format="%d%%")
    scenario = simulate_profit(base_revenue, base_profit, price, marketing, staffing, expense)
    with results:
        a, b, c = st.columns(3)
        a.metric("Projected revenue", f"${scenario['revenue']:,.0f}", f"${scenario['revenue_change']:+,.0f}")
        b.metric("Projected profit", f"${scenario['profit']:,.0f}", f"${scenario['profit_change']:+,.0f}")
        c.metric("Projected margin", f"{scenario['margin']:.1f}%")
        compare = pd.DataFrame({"Scenario": ["Current 90 days", "Modeled scenario"], "Revenue": [base_revenue, scenario["revenue"]], "Profit": [base_profit, scenario["profit"]]})
        melted = compare.melt("Scenario", var_name="Metric", value_name="Amount")
        fig = px.bar(melted, x="Scenario", y="Amount", color="Metric", barmode="group", color_discrete_map={"Revenue": CYAN, "Profit": ORANGE})
        fig.update_layout(template=plot_template, yaxis_tickprefix="$", legend_orientation="h")
        st.plotly_chart(fig, width="stretch", config=chart_config)
    st.markdown("**Model assumptions:** −1.35 price elasticity, diminishing marketing lift, capacity-linked volume, 43% contribution margin, and fixed-cost adjustments. In a client engagement these assumptions would be estimated from that client's history.")

elif page == "ETL & Data Management":
    st.markdown('<div class="section-label">DATA ENGINEERING</div>', unsafe_allow_html=True)
    st.subheader("From imperfect source data to analytics-ready tables")
    clean, report, sql_result = clean_and_load(data["raw_orders"])
    a, b, c, d = st.columns(4)
    a.metric("Raw rows", f"{len(data['raw_orders']):,}")
    b.metric("Validated rows", f"{len(clean):,}")
    c.metric("Fields standardized", "9")
    d.metric("Destination", "SQLite")
    st.markdown("#### Automated quality controls")
    st.dataframe(report, width="stretch", hide_index=True)
    left, right = st.columns(2)
    with left:
        st.markdown("#### Raw source sample")
        st.dataframe(data["raw_orders"].tail(12), width="stretch", hide_index=True)
    with right:
        st.markdown("#### Curated analytics table")
        st.dataframe(clean.tail(12), width="stretch", hide_index=True)
    st.markdown("#### SQL aggregation from the in-memory warehouse")
    st.code("SELECT channel, COUNT(DISTINCT order_id), SUM(revenue), AVG(revenue)\nFROM fact_orders GROUP BY channel ORDER BY revenue DESC;", language="sql")
    st.dataframe(sql_result.style.format({"revenue": "${:,.2f}", "avg_order_value": "${:,.2f}"}), width="stretch", hide_index=True)

else:
    st.markdown('<div class="section-label">AUTOMATED DECISION SUPPORT</div>', unsafe_allow_html=True)
    st.subheader("Data-grounded insights in plain English")
    st.caption("These narratives are generated locally from calculated results. No external AI service receives the data, and no paid API is required.")
    for insight in generate_insights(daily, forecast, segments, inventory):
        st.markdown(f'<div class="insight {insight["level"]}"><b>{insight["title"]}</b><br>{insight["text"]}</div>', unsafe_allow_html=True)
    st.markdown("#### Suggested next actions")
    st.markdown("1. Review high-value at-risk accounts with sales leadership.\n2. Approve or adjust the priority replenishment plan.\n3. Use the 30-day forecast in cash-flow and staffing planning.\n4. Test pricing changes on a limited product group before broad rollout.")

st.markdown("---")
st.markdown('<p class="small-note">Performax Data Solutions · Interactive capability demonstration · All names, transactions, and results are synthetic.</p>', unsafe_allow_html=True)
