
import os
from pathlib import Path

import numpy as np
import pandas as pd

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse


# ==========================================
# 1. Project configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[2]

ARTIFACTS = Path(os.environ.get(
    "DEMANDIQ_ARTIFACTS",
    str(ROOT / "artifacts")
))

UNCERTAINTY_PATH = ARTIFACTS / "forecast_uncertainty"

KEYS = ["item_id", "store_id"]

RESIDUAL_COLUMNS = [
    f"residual_{i:02d}"
    for i in range(1, 25)
]


# ==========================================
# 2. Load existing forecast artifacts
# ==========================================

print("Loading DemandIQ forecast artifacts...")

forecasts = pd.read_parquet(
    UNCERTAINTY_PATH /
    "probabilistic_forecasts.parquet"
)

residuals = pd.read_parquet(
    UNCERTAINTY_PATH /
    "residual_pool.parquet"
)

coverage = pd.read_csv(
    UNCERTAINTY_PATH /
    "quantile_coverage.csv"
)

data = forecasts.merge(
    residuals,
    on=KEYS,
    how="inner",
    validate="one_to_one"
)

if (
    len(data) != 30490
    or len(forecasts) != len(data)
    or len(residuals) != len(data)
):
    raise ValueError(
        "Invalid number of product-store combinations"
    )

numeric_columns = [
    "point_forecast",
    "P50",
    "P90",
    "P95"
] + RESIDUAL_COLUMNS

if not np.isfinite(
    data[numeric_columns].to_numpy(dtype=float)
).all():
    raise ValueError("Invalid forecasting values")

indexed_data = data.set_index(
    ["store_id", "item_id"]
)

STORES = sorted(
    data["store_id"].unique().tolist()
)

print("Stores loaded:", len(STORES))
print("Forecast combinations loaded:", len(data))


# ==========================================
# 3. Initialize FastAPI
# ==========================================

app = FastAPI(
    title="DemandIQ API",
    description=(
        "Retail demand forecasting, "
        "probabilistic forecasting and "
        "inventory risk decision support"
    ),
    version="1.0.0"
)


# ==========================================
# 4. Product lookup
# ==========================================

def get_product(store_id, item_id):

    key = (store_id, item_id)

    if key not in indexed_data.index:
        raise HTTPException(
            404,
            "Product-store combination not found"
        )

    return indexed_data.loc[key]


# ==========================================
# 5. Root endpoint
# ==========================================

@app.get("/")
def home():

    return {
        "application": "DemandIQ",
        "version": "1.0.0",
        "status": "running",
        "documentation": "/docs",
        "dashboard": "/dashboard"
    }


# ==========================================
# 6. Health check
# ==========================================

@app.get("/health")
def health():

    return {
        "status": "healthy",
        "stores": len(STORES),
        "product_store_combinations": len(data),
        "forecast_data_loaded": True,
        "residuals_per_series": len(
            RESIDUAL_COLUMNS
        )
    }


# ==========================================
# 7. Retrieve stores
# ==========================================

@app.get("/stores")
def get_stores():

    return {
        "total_stores": len(STORES),
        "stores": STORES
    }


# ==========================================
# 8. Retrieve products
# ==========================================

@app.get("/products/{store_id}")
def get_products(
    store_id: str,
    search: str = "",
    offset: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=3049)
):

    if store_id not in STORES:

        raise HTTPException(
            404,
            "Store not found"
        )

    products = sorted(
        data.loc[
            data["store_id"] == store_id,
            "item_id"
        ].unique().tolist()
    )

    if search:

        products = [
            p for p in products
            if search.lower() in p.lower()
        ]

    return {
        "store_id": store_id,
        "total_products": len(products),
        "offset": offset,
        "limit": limit,
        "products": products[offset:offset + limit]
    }


# ==========================================
# 9. Probabilistic forecast
# ==========================================

@app.get("/forecast/{store_id}/{item_id}")
def get_forecast(
    store_id: str,
    item_id: str
):

    row = get_product(store_id, item_id)

    return {
        "store_id": store_id,

        "item_id": item_id,

        "forecast_start": str(
            row["forecast_start"]
        ),

        "forecast_end": str(
            row["forecast_end"]
        ),

        "forecast_horizon_days": 28,

        "point_forecast": float(
            row["point_forecast"]
        ),

        "daily_average_forecast": round(
            float(row["point_forecast"]) / 28,
            4
        ),

        "simulated_mean": round(
            float(row["simulated_mean"]), 2
        ),

        "P50": float(row["P50"]),

        "P90": float(row["P90"]),

        "P95": float(row["P95"]),

        "safety_stock_P90": int(
            row["safety_stock_P90"]
        ),

        "safety_stock_P95": int(
            row["safety_stock_P95"]
        ),

        "simulation_method":
            "Monte Carlo residual bootstrap",

        "simulation_count": int(
            row["simulations"]
        )
    }


# ==========================================
# 10. Inventory risk
# ==========================================

@app.get("/inventory-risk")
def inventory_risk(
    store_id: str,
    item_id: str,
    available_units: int = Query(
        ..., ge=0, le=1000000000
    ),
    service_level: int = Query(95)
):

    # Corrected indentation and validation

    if service_level not in (90, 95):

        raise HTTPException(
            status_code=422,
            detail="Service level must be 90 or 95"
        )

    row = get_product(store_id, item_id)

    point_forecast = float(
        row["point_forecast"]
    )

    historical_errors = row[
        RESIDUAL_COLUMNS
    ].to_numpy(dtype=float)

    demand_scenarios = np.maximum(
        point_forecast + historical_errors,
        0
    )

    # Stockout probability

    stockout_probability = float(
        np.mean(
            demand_scenarios > available_units
        ) * 100
    )

    # Expected shortage

    expected_shortage = float(
        np.maximum(
            demand_scenarios - available_units,
            0
        ).mean()
    )

    # Expected leftover inventory

    expected_leftover = float(
        np.maximum(
            available_units - demand_scenarios,
            0
        ).mean()
    )

    # Recommended stock target

    stock_target = int(
        np.ceil(
            np.quantile(
                demand_scenarios,
                service_level / 100,
                method="inverted_cdf"
            )
        )
    )

    # Recommended replenishment

    recommended_order = max(
        stock_target - available_units,
        0
    )

    # Safety stock

    safety_stock = max(
        int(
            np.ceil(
                stock_target - point_forecast
            )
        ),
        0
    )

    inventory_after_order = (
        available_units + recommended_order
    )

    # Stockout risk after replenishment

    risk_after_order = float(
        np.mean(
            demand_scenarios >
            inventory_after_order
        ) * 100
    )

    # Expected shortage after replenishment

    shortage_after_order = float(
        np.maximum(
            demand_scenarios -
            inventory_after_order,
            0
        ).mean()
    )

    # Inventory decision

    if available_units < stock_target:

        decision = "REPLENISH"

    elif available_units == stock_target:

        decision = "AT_TARGET"

    else:

        decision = "ABOVE_TARGET"

    return {
        "store_id": store_id,

        "item_id": item_id,

        "forecast_horizon_days": 28,

        "available_inventory": available_units,

        "point_forecast": point_forecast,

        "service_level_target_pct":
            service_level,

        "stockout_probability_pct":
            round(stockout_probability, 2),

        "expected_shortage_units":
            round(expected_shortage, 2),

        "expected_leftover_units":
            round(expected_leftover, 2),

        "recommended_stock_target":
            stock_target,

        "safety_stock_units":
            safety_stock,

        "recommended_order_units":
            recommended_order,

        "inventory_after_order":
            inventory_after_order,

        "stockout_risk_after_order_pct":
            round(risk_after_order, 2),

        "expected_shortage_after_order":
            round(shortage_after_order, 2),

        "decision": decision,

        "risk_method":
            "Empirical residual distribution",

        "historical_scenarios":
            len(demand_scenarios),

        "assumption":
            "Inventory replenishment available "
            "before forecast demand occurs",

        "calibration_warning":
            "Modeled service level is not "
            "a guaranteed actual service level"
    }


# ==========================================
# 11. Overall forecast summary
# ==========================================

@app.get("/summary")
def summary():

    store_summary = (
        data.groupby("store_id")
        .agg(
            total_products=("item_id", "count"),
            forecast_units=("point_forecast", "sum")
        )
        .reset_index()
    )

    return {
        "total_stores": len(STORES),

        "total_product_store_combinations":
            len(data),

        "forecast_horizon_days": 28,

        "total_forecasted_units":
            round(
                float(
                    data["point_forecast"].sum()
                ), 2
            ),

        "future_simulations":
            int(data["simulations"].sum()),

        "store_summary":
            store_summary.to_dict(
                orient="records"
            ),

        "quantile_coverage":
            coverage.to_dict(
                orient="records"
            )
    }


# ==========================================
# 12. Serve the business dashboard
# ==========================================

@app.get("/dashboard", include_in_schema=False)
def dashboard():

    dashboard_path = (
        ROOT / "frontend" / "dashboard.html"
    )

    if not dashboard_path.is_file():

        raise HTTPException(
            status_code=404,
            detail="Create frontend/dashboard.html first"
        )

    return FileResponse(
        dashboard_path,
        media_type="text/html"
    )
