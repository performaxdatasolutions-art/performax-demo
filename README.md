# Performax Analytics Demo

A deployment-ready Streamlit demonstration of Performax Data Solutions' analytics, predictive modeling, customer intelligence, inventory planning, optimization, and data engineering capabilities.

The application uses **only deterministic synthetic data**. It contains no real client information and requires no paid APIs.

## What the demo includes

- Executive dashboard with interactive revenue, profit, margin, channel, and order KPIs
- Two fitted forecasting models (ridge regression and random forest), a seasonal-naive baseline, and a strict 90-day holdout evaluation
- 30-day recursive revenue forecast with an indicative uncertainty interval
- K-means customer segmentation using recency, frequency, and monetary value
- Demand-based inventory reorder points, safety stock, and replenishment recommendations
- Interactive pricing, marketing, staffing, and expense scenario planning
- A visible ETL workflow that detects quality issues, cleans records, and queries an in-memory SQLite warehouse
- Automated, data-grounded narrative insights without an external AI service
- Responsive Performax-branded interface designed for embedding in the existing Wix site

## Run locally

Python 3.11 is recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
streamlit run app.py
```

Run the automated checks:

```bash
pytest -q
```

## Deploy free on Streamlit Community Cloud

1. Push this repository to GitHub with `app.py` at the repository root.
2. Sign in at [share.streamlit.io](https://share.streamlit.io/) with GitHub.
3. Choose **Create app** and select `performaxdatasolutions-art/performax-demo`.
4. Select the default branch and set the main file path to `app.py`.
5. Choose an available `*.streamlit.app` address and deploy.
6. After deployment, open every module once to warm the model/data caches.

No secrets, database credentials, or API keys are required.

## Embed in Wix without replacing the website

Keep the existing Wix pages, header, footer, navigation, and domain. The Streamlit application is added only to the existing **Interactive Demo** page.

1. In Wix, open **Interactive Demo** in the site editor.
2. Select **Add Elements (+) → Embed Code → Embed a Site**.
3. Enter the deployed URL with `?embed=true`, for example:

   ```text
   https://YOUR-APP-NAME.streamlit.app/?embed=true
   ```

4. Make the embed full width. Start with a desktop height of about `1000–1200 px`; adjust after previewing each module.
5. Check desktop, tablet, and mobile layouts in Wix Preview. On mobile, a dedicated “Open interactive demo” button can provide a better experience if the iframe feels cramped.
6. Publish the Wix page. Future GitHub/Streamlit updates appear inside the embed without rebuilding the Wix site.

If Wix offers a raw HTML iframe instead, use:

```html
<iframe
  src="https://YOUR-APP-NAME.streamlit.app/?embed=true"
  title="Performax Analytics Demo"
  width="100%"
  height="1100"
  style="border:0; border-radius:12px;"
  loading="lazy"
  allow="fullscreen">
</iframe>
```

## Project layout

```text
app.py                       Streamlit interface and navigation
performax/data.py            Synthetic data generator
performax/analytics.py       Models, segmentation, inventory, optimization, ETL
performax/insights.py        Local narrative insight engine
tests/test_analytics.py      Automated functional/model checks
.streamlit/config.toml       Theme and server settings
requirements.txt             Deployment dependencies
```

## Modeling notes and limitations

- Forecast scores are calculated on unseen observations; the holdout window is never used to fit evaluated models.
- The interval around future forecasts is an indicative error band based on holdout RMSE, not a formal probabilistic confidence interval.
- Optimization assumptions are shown in the interface and are illustrative. A production engagement would estimate elasticity and cost relationships from the client's data.
- Customer and inventory results are demonstrations, not operational recommendations.
- Public Streamlit Community Cloud apps may sleep when inactive and have resource limits.

## Privacy and security

- All people, businesses, products, transactions, and financial figures are generated.
- The app makes no outbound API calls.
- Do not add client exports, credentials, or `.streamlit/secrets.toml` to Git.

© Performax Data Solutions. Demonstration code.
