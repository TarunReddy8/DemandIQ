
"""Run from DemandIQ with .venv-api/bin/python.
Creates a separate release folder.
"""

import argparse
import hashlib
import importlib.metadata as md
import json
import platform
import re
import shutil
import tempfile

from datetime import datetime, timezone
from pathlib import Path


# ==========================================
# STAGE 1: Application monitoring code
# ==========================================

MONITORED_API = '''\
"""Instrument the existing DemandIQ serving app."""

import logging
from time import perf_counter

from fastapi import Request
from fastapi.responses import Response

from prometheus_client import (
    Counter,
    Histogram,
    CONTENT_TYPE_LATEST,
    generate_latest
)

import pandas as pd

from serving_api import app, ARTIFACTS, coverage


logger = logging.getLogger("uvicorn.error")


# HTTP request counter

REQUESTS = Counter(
    "demandiq_http_requests",
    "HTTP requests",
    ["method", "route", "status"]
)


# API latency monitoring

LATENCY = Histogram(
    "demandiq_http_request_duration_seconds",
    "Request duration",
    ["method", "route"]
)


# Monitoring middleware

@app.middleware("http")
async def measure(request: Request, call_next):

    if request.url.path == "/metrics":
        return await call_next(request)

    started = perf_counter()

    status = 500

    try:

        response = await call_next(request)

        status = response.status_code

        return response

    finally:

        route = getattr(
            request.scope.get("route"),
            "path",
            "unmatched"
        )

        method = (
            request.method
            if request.method in {
                "GET", "HEAD", "POST", "OPTIONS"
            }
            else "OTHER"
        )

        elapsed = perf_counter() - started

        REQUESTS.labels(
            method,
            route,
            str(status)
        ).inc()

        LATENCY.labels(
            method,
            route
        ).observe(elapsed)

        logger.info(
            "route=%s method=%s status=%s duration_ms=%.2f",
            route,
            method,
            status,
            elapsed * 1000
        )


# Prometheus endpoint

@app.get("/metrics", include_in_schema=False)
def metrics():

    return Response(
        generate_latest(),
        headers={
            "Content-Type": CONTENT_TYPE_LATEST
        }
    )


# Historical model performance monitoring

@app.get("/model-monitor")
def model_monitor():

    tests = pd.read_csv(
        ARTIFACTS /
        "final_forecast" /
        "test_metrics.csv"
    )

    report = coverage.copy()

    report["coverage_gap_pp"] = (
        report["observed_coverage_pct"]
        -
        report["nominal_coverage_pct"]
    ).round(2)

    under = report.loc[
        (
            report["nominal_coverage_pct"] > 50
        )
        &
        (
            report["coverage_gap_pp"] < 0
        ),
        "quantile"
    ].tolist()

    return {

        "status":
            "warning" if under else "ok",

        "evaluation_type":
            "historical_replay",

        "historical_test_period":
            "2016-04-25 to 2016-05-22",

        "forecast_period":
            "2016-05-23 to 2016-06-19",

        "test_metrics":
            tests.to_dict(orient="records"),

        "quantile_coverage":
            report.to_dict(orient="records"),

        "undercovered_upper_quantiles":
            under,

        "live_actuals_available":
            False,

        "live_drift_assessed":
            False,

        "note":
            "Historical quality report only. "
            "Warning means an upper quantile "
            "fell below nominal coverage. "
            "Live accuracy and drift require "
            "new actual sales."
    }
'''


# ==========================================
# STAGE 2: Automated API testing code
# ==========================================

SMOKE_TEST = '''\
"""End-to-end checks for the DemandIQ API."""

import json
import math
import sys

from urllib.request import urlopen
from urllib.error import HTTPError


base = (
    sys.argv[1]
    if len(sys.argv) > 1
    else "http://127.0.0.1:8001"
).rstrip("/")


def get(path, as_json=True):

    with urlopen(
        base + path,
        timeout=120
    ) as response:

        assert response.status == 200, path

        body = response.read().decode()

    return json.loads(body) if as_json else body


# Health check

health = get("/health")

assert health["stores"] == 10

assert (
    health["product_store_combinations"]
    == 30490
)

print("Health check: PASS")


# Stores and products

assert len(get("/stores")["stores"]) == 10

assert len(
    get("/products/CA_1?limit=3049")["products"]
) == 3049

print("Store and product endpoints: PASS")


# Forecast verification

forecast = get(
    "/forecast/CA_1/HOBBIES_1_001"
)

assert math.isclose(
    forecast["point_forecast"],
    33.0
)

assert (
    forecast["P50"]
    <= forecast["P90"]
    <= forecast["P95"]
)

print("Forecast endpoint: PASS")


# Inventory recommendation verification

for level, order, risk in [
    (90, 9, 8.33),
    (95, 11, 4.17)
]:

    query = (
        "/inventory-risk?"
        "store_id=CA_1"
        "&item_id=HOBBIES_1_001"
        "&available_units=30"
        f"&service_level={level}"
    )

    result = get(query)

    assert (
        result["recommended_order_units"]
        == order
    ), result

    assert math.isclose(
        result["stockout_probability_pct"],
        75.0
    )

    assert math.isclose(
        result["stockout_risk_after_order_pct"],
        risk
    )

    print(
        f"P{level}: order {order}, "
        f"modeled remaining risk {risk}% - PASS"
    )


# Invalid request verification

invalid_requests = [

    (
        "/forecast/invalid/invalid",
        404
    ),

    (
        "/inventory-risk?"
        "store_id=CA_1"
        "&item_id=HOBBIES_1_001"
        "&available_units=30"
        "&service_level=80",
        422
    )
]

for path, expected in invalid_requests:

    try:

        get(path)

    except HTTPError as exc:

        assert exc.code == expected, (
            path, exc.code
        )

    else:

        raise AssertionError(
            f"Expected HTTP {expected}: {path}"
        )

print("Invalid input validation: PASS")


# Summary verification

assert math.isclose(
    get("/summary")["total_forecasted_units"],
    1231764.0
)

print("Forecast summary: PASS")


# Dashboard verification

assert "DemandIQ" in get(
    "/dashboard",
    False
)

print("Dashboard HTML delivery: PASS")


# Model monitoring verification

monitor = get("/model-monitor")

assert (
    monitor["evaluation_type"]
    == "historical_replay"
)

print("Model monitoring: PASS")


# Prometheus verification

assert (
    "demandiq_http_requests_total"
    in get("/metrics", False)
)

print("Prometheus metrics: PASS")


print("\\nAll HTTP smoke tests passed.")

print(
    "Note: dashboard check verifies HTML delivery, "
    "not browser JavaScript rendering."
)
'''


# ==========================================
# STAGE 3: GitHub README documentation
# ==========================================

README = '''\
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

'''


# ==========================================
# STAGE 4: Gitignore configuration
# ==========================================

IGNORE = '''\
# Virtual environments

.venv*/
venv/

# Airflow

.airflow/

# Environment variables and secrets

.env
.env.*

# Databases

*.db
*.db-*
*.sqlite*

# Python cache

__pycache__/
*.py[cod]
.pytest_cache/

# Operating system files

.DS_Store

# MLflow generated files

mlruns/
mlartifacts/

# Pipeline execution outputs

pipeline_runs/

# Large datasets

data/raw/
data/silver/
data/gold*/
'''


# ==========================================
# STAGE 5: Required deployment artifacts
# ==========================================

ARTIFACTS = [

    "artifacts/forecast_uncertainty/"
    "probabilistic_forecasts.parquet",

    "artifacts/forecast_uncertainty/"
    "residual_pool.parquet",

    "artifacts/forecast_uncertainty/"
    "quantile_coverage.csv",

    "artifacts/final_forecast/"
    "test_metrics.csv"
]


REQUIRED = [

    "src/demandiq/serving_api.py",

    "frontend/dashboard.html",

    *ARTIFACTS
]


# ==========================================
# STAGE 6: Optional original source files
# ==========================================

OPTIONAL = [

    f"scripts/{name}.py"

    for name in (

        "spark_etl_demo",

        "spark_etl_full",

        "read_silver",

        "feature_engineering",

        "train_model",

        "train_boosting_models",

        "tune_models",

        "train_all_stores",

        "generate_forecasts",

        "forecast_uncertainty",

        "inventory_risk",

        "track_experiments",

        "prepare_demandiq_release"
    )

] + [

    "airflow_dags/demandiq_forecast_dag.py",

    "data/scenarios/demo_inventory.csv"
]


# ==========================================
# STAGE 7: Release preparation function
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description=__doc__
    )

    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd()
    )

    parser.add_argument(
        "--output",
        type=Path
    )

    args = parser.parse_args()

    root = args.root.resolve()

    out = (
        args.output
        or root.parent / "DemandIQ-release"
    ).resolve()


    # Prevent accidental overwriting

    if (
        out.exists()
        or out == root
        or root in out.parents
    ):

        raise SystemExit(
            "Choose a new output folder outside "
            "the original project. Existing folders "
            "are not overwritten."
        )


    print("\n" + "=" * 60)

    print("DEMANDIQ RELEASE PREPARATION")

    print("=" * 60)

    print("Source project:", root)

    print("Release destination:", out)


    # ======================================
    # STAGE 8: Validate required files
    # ======================================

    print("\n--- VALIDATING REQUIRED FILES ---")

    missing = [

        name

        for name in REQUIRED

        if not (root / name).is_file()
    ]

    if missing:

        raise SystemExit(
            "Missing required files:\n"
            + "\n".join(missing)
        )

    for name in REQUIRED:

        print("Found:", name)


    # ======================================
    # STAGE 9: Generate dependencies
    # ======================================

    print("\n--- GENERATING REQUIREMENTS ---")

    packages = (

        "fastapi",

        "uvicorn",

        "numpy",

        "pandas",

        "pyarrow",

        "prometheus-client"
    )

    requirements = "\n".join(

        f"{name}=={md.version(name)}"

        for name in packages

    ) + "\n"

    print(requirements)


    # ======================================
    # STAGE 10: Verify artifact sizes
    # ======================================

    print("\n--- CHECKING FILE SIZES ---")

    for name in REQUIRED:

        size = (root / name).stat().st_size

        print(
            name,
            f"{size / 1024**2:.2f} MB"
        )

        if size >= 100 * 1024**2:

            raise SystemExit(
                "File exceeds release size limit: "
                + name
            )


    # ======================================
    # STAGE 11: Create temporary workspace
    # ======================================

    out.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with tempfile.TemporaryDirectory(

        prefix=".demandiq-release-",

        dir=out.parent

    ) as temporary:

        dest = Path(temporary) / "release"

        dest.mkdir()


        # ==================================
        # STAGE 12: Copy project files
        # ==================================

        print("\n--- COPYING RELEASE FILES ---")

        for name in REQUIRED + OPTIONAL:

            source = root / name

            if not source.is_file():

                print(
                    "Optional source not copied:",
                    name
                )

                continue

            target = dest / name

            target.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            shutil.copyfile(
                source,
                target
            )

            print("Copied:", name)


        # ==================================
        # STAGE 13: Update cloud dashboard
        # ==================================

        dashboard = (
            dest /
            "frontend/dashboard.html"
        )

        html = dashboard.read_text(
            encoding="utf-8"
        )

        # Remove links to local-only services

        html = re.sub(

            r'<a\b[^>]*href=[\'"]'
            r'http://(?:127\.0\.0\.1|localhost)'
            r':(?:5000|8080)[^\'"]*[\'"]'
            r'[^>]*>.*?</a>',

            "",

            html,

            flags=re.I | re.S
        )

        # Add monitoring links

        html = html.replace(

            "</nav>",

            '<a href="/model-monitor">'
            'Model Quality</a> '
            '<a href="/metrics">'
            'API Metrics</a></nav>',

            1
        )

        dashboard.write_text(
            html,
            encoding="utf-8"
        )


        # ==================================
        # STAGE 14: Generate new files
        # ==================================

        print("\n--- GENERATING RELEASE FILES ---")

        files = {

            "src/demandiq/monitored_api.py":
                MONITORED_API,

            "monitoring/smoke_test.py":
                SMOKE_TEST,

            "README.md":
                README,

            ".gitignore":
                IGNORE,

            "requirements.txt":
                requirements,

            ".python-version":
                platform.python_version() + "\n"
        }

        for name, content in files.items():

            path = dest / name

            path.parent.mkdir(
                parents=True,
                exist_ok=True
            )

            path.write_text(
                content,
                encoding="utf-8"
            )

            print("Created:", name)


        # ==================================
        # STAGE 15: Generate release manifest
        # ==================================

        print("\n--- GENERATING RELEASE MANIFEST ---")

        manifest = {

            "created_utc":
                datetime.now(
                    timezone.utc
                ).isoformat(),

            "forecast_period":
                "2016-05-23 to 2016-06-19",

            "source":
                "Original validated local artifacts",

            "files": {}
        }

        for name in ARTIFACTS:

            path = dest / name

            with path.open("rb") as file:

                digest = hashlib.file_digest(
                    file,
                    "sha256"
                ).hexdigest()

            manifest["files"][name] = {

                "bytes":
                    path.stat().st_size,

                "sha256":
                    digest
            }

            print("Fingerprint created:", name)

        (
            dest /
            "release_manifest.json"
        ).write_text(

            json.dumps(
                manifest,
                indent=2
            ) + "\n",

            encoding="utf-8"
        )


        # ==================================
        # STAGE 16: Validate Python syntax
        # ==================================

        print("\n--- VALIDATING PYTHON CODE ---")

        python_files = [

            "src/demandiq/serving_api.py",

            "src/demandiq/monitored_api.py",

            "monitoring/smoke_test.py"
        ]

        for name in python_files:

            compile(

                (dest / name).read_text(
                    encoding="utf-8"
                ),

                name,

                "exec"
            )

            print("Syntax validation passed:", name)


        # Publish the completed local release

        dest.rename(out)


    # ======================================
    # STAGE 17: Final summary
    # ======================================

    total_bytes = sum(

        info["bytes"]

        for info in manifest["files"].values()
    )

    print("\n" + "=" * 60)

    print("DEMANDIQ RELEASE SUMMARY")

    print("=" * 60)

    print("Release created:", out)

    print(
        "Forecast artifact size:",
        round(total_bytes / 1024**2, 2),
        "MB"
    )

    print("Original project unchanged.")

    print("Monitoring code generated.")

    print("Automated API tests generated.")

    print("GitHub README generated.")

    print("Deployment requirements generated.")

    print("Release manifest generated.")

    print(
        "Review copied source and data publication "
        "rights before uploading."
    )

    print(
        "\nDemandIQ release preparation "
        "completed successfully!"
    )


if __name__ == "__main__":

    main()
