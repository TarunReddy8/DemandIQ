# DemandIQ - Retail Forecasting & Inventory Intelligence

An independent end-to-end machine learning and MLOps
portfolio project demonstrating retail sales forecasting,
uncertainty estimation and inventory decision support.

This project uses historical Walmart M5 data.
It is not a live Walmart system or an employer project.


## Business Problem

Retail businesses need reliable demand forecasts
to support inventory planning, reduce potential
stockouts and improve replenishment decisions.

DemandIQ combines historical sales forecasting,
probabilistic modeling and inventory risk analysis
in an interactive business application.


## Architecture

```mermaid
flowchart TD

    A[Historical M5 Dataset] --> B[PySpark ETL]

    B --> C[Feature Engineering]

    C --> D[Model Training and Backtesting]

    D --> E[Fixed-Origin Mean Forecast]

    E --> F[Monte Carlo Simulation]

    F --> G[P50 P90 P95 Forecasts]

    G --> H[Inventory Risk Analysis]

    D --> I[MLflow Experiment Tracking]

    J[Apache Airflow] -. Orchestration .-> E

    J -. Orchestration .-> F

    J -. Orchestration .-> H

    E --> K[Forecast Artifacts]

    G --> K

    K --> L[FastAPI Backend]

    L --> M[Business Dashboard]

    L --> N[Prometheus Monitoring]
```


## Project Results

| Metric | Result |
| --- | ---: |
| Historical observations | 59,181,090 |
| Total stores | 10 |
| Unique products | 3,049 |
| Product-store combinations | 30,490 |
| Forecast horizon | 28 days |
| Future daily predictions | 853,720 |
| Total forecasted units | 1,231,764 |
| Future Monte Carlo draws | 60,980,000 |
| Historical Monte Carlo draws | 60,980,000 |
| MLflow experiment runs | 20 |
| Airflow tasks | 6 |
| Observed Airflow execution time | 51.2 seconds |


## Machine Learning Model Evaluation

Models evaluated:

- Seasonal Naive
- Rolling Mean
- Fixed-Origin Mean
- Spark Gradient Boosted Trees
- XGBoost
- LightGBM

The selected forecasting approach is Fixed-Origin Mean.


### Historical Test Results

| Metric | Seasonal Naive | Fixed-Origin Mean |
| --- | ---: | ---: |
| MAE | 1.2840 | 1.0657 |
| RMSE | 2.8292 | 2.2430 |
| WAPE | 89.00% | 73.86% |

The selected approach reduced retrospective MAE
by approximately 17% and RMSE by approximately 21%.

The historical test period was inspected during
development and is not a pristine independent holdout.


## Probabilistic Forecasting

Empirical residual bootstrapping was implemented
using 24 historical forecasting errors per
product-store combination.

Each combination uses 2,000 Monte Carlo draws.

| Quantile | Target Coverage | Observed Coverage |
| --- | ---: | ---: |
| P50 | 50% | 50.75% |
| P90 | 90% | 87.21% |
| P95 | 95% | 91.58% |

Upper quantiles underestimate historical uncertainty.
The nominal service levels are not guaranteed.


## Inventory Decision Support

The inventory engine calculates:

- Stockout probability
- Expected inventory shortage
- Expected leftover inventory
- Safety stock requirements
- Recommended replenishment quantity
- Modeled stockout risk after replenishment

In a five-row hypothetical inventory scenario,
the P95 policy recommended 30 additional units
and reduced modeled expected shortage from
9.38 units to 0.46 units.

This represents an approximately 95% modeled
shortage reduction, not observed business savings.


## Technology Stack

| Layer | Technologies |
| --- | --- |
| Programming | Python, JavaScript, HTML, CSS |
| Data Engineering | PySpark, Pandas, NumPy |
| Storage | Parquet, CSV |
| Machine Learning | XGBoost, LightGBM, Spark GBT |
| Risk Modeling | Monte Carlo, Empirical Bootstrap |
| Experiment Tracking | MLflow |
| Orchestration | Apache Airflow |
| Backend | FastAPI, Uvicorn |
| Monitoring | Prometheus |
| Deployment | Render, GitHub |


## Local Serving Instructions

Python 3.11 is the original development runtime.

```bash
python -m venv .venv

source .venv/bin/activate

python -m pip install -r requirements.txt

python -m uvicorn monitored_api:app --app-dir src/demandiq --host 127.0.0.1 --port 8001
```

Open:

http://127.0.0.1:8001/dashboard


## API Endpoints

| Endpoint | Purpose |
| --- | --- |
| /health | Application health |
| /stores | Retrieve stores |
| /products/{store_id} | Retrieve products |
| /forecast/{store_id}/{item_id} | Probabilistic forecast |
| /inventory-risk | Inventory recommendation |
| /summary | Forecast summary |
| /dashboard | Business dashboard |
| /docs | Swagger documentation |
| /metrics | Prometheus metrics |
| /model-monitor | Historical model quality |


## Automated Testing

```bash
python monitoring/smoke_test.py http://127.0.0.1:8001
```


## Cloud Deployment

Create a Render Python Web Service.

Build command:

```bash
python -m pip install -r requirements.txt
```

Start command:

```bash
python -m uvicorn monitored_api:app --app-dir src/demandiq --host 0.0.0.0 --port $PORT --workers 1
```

Health check path:

/health

Select the Free instance type if available.

Free hosting may suspend the application when idle.

The deployed application serves a fixed forecasting
snapshot. Spark, Airflow and MLflow run locally.

To update the deployed snapshot, generate a new
release and redeploy.


## Monitoring

Application monitoring includes:

- HTTP request count
- HTTP response status
- Request duration
- Application health

Model quality monitoring includes:

- MAE
- RMSE
- WAPE
- BIAS
- Quantile coverage
- Historical calibration warnings

Prometheus metrics are process-local and reset
when the application restarts.

A persistent Prometheus collector is not installed
by this release.

Live model accuracy and drift monitoring require
new actual sales observations.


## Dataset

Historical Walmart M5 Forecasting dataset.

Kaggle source:

https://www.kaggle.com/competitions/m5-forecasting-accuracy

Zenodo mirror:

https://doi.org/10.5281/zenodo.10203108

Obtain data under the applicable source terms.

Raw datasets and large intermediate data layers
are intentionally excluded from this release.

Confirm redistribution permission before
publishing derived forecast and residual artifacts
or exposing their contents through a public API.


## Reproducibility

The release includes serving artifacts and
available source scripts from the original
development workspace.

The serving requirements do not include the
full PySpark, MLflow or Airflow environments.

Use separate environments to reproduce the
original training and orchestration pipeline.

The Airflow DAG assumes the original local
project layout and historical data.

Artifact file fingerprints are recorded in
release_manifest.json.


## Limitations

- Historical sales are a proxy for demand.
- Actual Walmart inventory balances are unavailable.
- Inventory quantities are user-provided scenarios.
- Supplier lead times and ordering costs are omitted.
- Replenishment is assumed available before demand.
- Forecasts are historical replay, not current sales.
- Only 24 historical residuals are used per series.
- Bootstrap draws do not add independent observations.
- Public deployment is an unauthenticated demo.
- Do not enter confidential inventory information.


## Live Cloud Application

DemandIQ is successfully deployed on Render Cloud.

### Application Links

- Business Dashboard: https://demandiq-algz.onrender.com/dashboard
- Swagger API: https://demandiq-algz.onrender.com/docs
- Health Check: https://demandiq-algz.onrender.com/health
- Prometheus Metrics: https://demandiq-algz.onrender.com/metrics
- Model Monitoring: https://demandiq-algz.onrender.com/model-monitor

### Cloud Deployment Verification

All automated HTTP smoke tests passed.

- Application health: PASS
- Store and product endpoints: PASS
- Forecast endpoint: PASS
- P90 inventory policy: PASS
- P95 inventory policy: PASS
- Invalid input validation: PASS
- Forecast summary: PASS
- Dashboard HTML delivery: PASS
- Model monitoring: PASS
- Prometheus metrics: PASS

The application serves historical M5 forecasting
artifacts and user-provided inventory scenarios.

Free cloud hosting may experience cold-start delays.

