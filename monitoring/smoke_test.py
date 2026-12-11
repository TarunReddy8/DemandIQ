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


print("\nAll HTTP smoke tests passed.")

print(
    "Note: dashboard check verifies HTML delivery, "
    "not browser JavaScript rendering."
)
