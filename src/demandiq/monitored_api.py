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
