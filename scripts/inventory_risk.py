
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


# ==========================================
# STAGE 1: Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

UNCERTAINTY_PATH = (
    ROOT / "artifacts" / "forecast_uncertainty"
)

OUTPUT_PATH = (
    ROOT / "artifacts" / "inventory_risk"
)

KEYS = ["item_id", "store_id"]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--inventory",
    required=True,
    help="Path to inventory scenario CSV"
)

parser.add_argument(
    "--service-level",
    type=int,
    choices=[90, 95],
    default=95
)

args = parser.parse_args()

SERVICE_LEVEL = args.service_level / 100

INVENTORY_PATH = Path(args.inventory)

if not INVENTORY_PATH.is_absolute():
    INVENTORY_PATH = ROOT / INVENTORY_PATH


# ==========================================
# STAGE 2: Load existing forecasts
# ==========================================

forecasts = pd.read_parquet(
    UNCERTAINTY_PATH /
    "probabilistic_forecasts.parquet"
)

residual_pool = pd.read_parquet(
    UNCERTAINTY_PATH /
    "residual_pool.parquet"
)

residual_columns = [
    f"residual_{i:02d}"
    for i in range(1, 25)
]

print("\n--- FORECAST DATA ---")

print(
    "Product-store combinations:",
    len(forecasts)
)

print(
    "Historical residuals per series:",
    len(residual_columns)
)


# ==========================================
# STAGE 3: Load inventory input
# ==========================================

inventory = pd.read_csv(
    INVENTORY_PATH,
    dtype={
        "item_id": str,
        "store_id": str
    }
)

required_columns = [
    "item_id",
    "store_id",
    "available_units"
]

missing_columns = [
    c for c in required_columns
    if c not in inventory.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns: {missing_columns}"
    )

inventory = inventory[required_columns].copy()

if inventory.empty:
    raise ValueError("Inventory file is empty")

if inventory[KEYS].isna().any().any():
    raise ValueError("Missing product/store IDs")

if inventory.duplicated(KEYS).any():
    raise ValueError(
        "Duplicate inventory combinations"
    )

inventory["available_units"] = pd.to_numeric(
    inventory["available_units"],
    errors="raise"
)

stock = inventory["available_units"].to_numpy(
    dtype=np.float64
)

if (
    not np.isfinite(stock).all()
    or (stock < 0).any()
    or (stock != np.floor(stock)).any()
):
    raise ValueError(
        "Inventory must be non-negative integers"
    )

print("\n--- INVENTORY INPUT ---")

print(
    "Inventory combinations:",
    len(inventory)
)

print(
    "Requested service-level target:",
    args.service_level
)


# ==========================================
# STAGE 4: Join inventory and forecasts
# ==========================================

selected_forecasts = forecasts[
    KEYS + [
        "point_forecast",
        "P50",
        "P90",
        "P95"
    ]
].rename(
    columns={
        "P50": "MC_P50",
        "P90": "MC_P90",
        "P95": "MC_P95"
    }
)

data = inventory.merge(
    selected_forecasts,
    on=KEYS,
    how="left",
    validate="one_to_one"
)

data = data.merge(
    residual_pool[
        KEYS + residual_columns
    ],
    on=KEYS,
    how="left",
    validate="one_to_one"
)

model_columns = [
    "point_forecast",
    "MC_P50",
    "MC_P90",
    "MC_P95"
] + residual_columns

invalid = data[
    model_columns
].isna().any(axis=1)

if invalid.any():

    print(
        data.loc[invalid, KEYS]
        .to_string(index=False)
    )

    raise ValueError(
        "Inventory contains unknown or "
        "incomplete product-store combinations"
    )

if not np.isfinite(
    data[model_columns].to_numpy(
        dtype=np.float64
    )
).all():
    raise ValueError("Invalid forecast values")


# ==========================================
# STAGE 5: Construct demand scenarios
# ==========================================

point_forecast = data[
    "point_forecast"
].to_numpy(dtype=np.float64)

available_inventory = data[
    "available_units"
].to_numpy(dtype=np.float64)

residuals = data[
    residual_columns
].to_numpy(dtype=np.float64)

# Each historical residual is assigned
# equal probability.

demand_scenarios = np.maximum(
    point_forecast[:, None] + residuals,
    0
)

print("\n--- DEMAND SCENARIOS ---")

print(
    "Scenario matrix shape:",
    demand_scenarios.shape
)


# ==========================================
# STAGE 6: Calculate stockout probability
# ==========================================

stockout_probability = (
    demand_scenarios >
    available_inventory[:, None]
).mean(axis=1)


# ==========================================
# STAGE 7: Expected shortage and leftover
# ==========================================

shortage_scenarios = np.maximum(
    demand_scenarios -
    available_inventory[:, None],
    0
)

leftover_scenarios = np.maximum(
    available_inventory[:, None] -
    demand_scenarios,
    0
)

expected_shortage = shortage_scenarios.mean(
    axis=1
)

expected_leftover = leftover_scenarios.mean(
    axis=1
)


# ==========================================
# STAGE 8: Calculate empirical quantiles
# ==========================================

quantiles = np.quantile(
    demand_scenarios,
    [0.50, 0.90, 0.95],
    axis=1,
    method="inverted_cdf"
).T

target_quantile = np.quantile(
    demand_scenarios,
    SERVICE_LEVEL,
    axis=1,
    method="inverted_cdf"
)

# Inventory must be expressed in whole units.

stock_target = np.ceil(
    target_quantile
).astype(np.int64)


# ==========================================
# STAGE 9: Safety stock and replenishment
# ==========================================

safety_stock = np.maximum(
    np.ceil(
        stock_target - point_forecast
    ),
    0
).astype(np.int64)

recommended_order = np.maximum(
    stock_target - available_inventory,
    0
).astype(np.int64)

inventory_after_order = (
    available_inventory +
    recommended_order
)

stockout_risk_after_order = (
    demand_scenarios >
    inventory_after_order[:, None]
).mean(axis=1)

expected_shortage_after_order = (
    np.maximum(
        demand_scenarios -
        inventory_after_order[:, None],
        0
    ).mean(axis=1)
)


# ==========================================
# STAGE 10: Build decision-support dataset
# ==========================================

result = data[
    KEYS + [
        "available_units",
        "point_forecast",
        "MC_P95"
    ]
].copy()

result["P50"] = quantiles[:, 0]
result["P90"] = quantiles[:, 1]
result["P95"] = quantiles[:, 2]

result["stockout_probability_pct"] = (
    stockout_probability * 100
)

result["expected_shortage_units"] = (
    expected_shortage
)

result["expected_leftover_units"] = (
    expected_leftover
)

result["service_level_target_pct"] = (
    args.service_level
)

result["recommended_stock_target"] = (
    stock_target
)

result["safety_stock_units"] = safety_stock

result["recommended_order_units"] = (
    recommended_order
)

result["inventory_after_order"] = (
    inventory_after_order.astype(np.int64)
)

result["stockout_risk_after_order_pct"] = (
    stockout_risk_after_order * 100
)

result["expected_shortage_after_order"] = (
    expected_shortage_after_order
)


# ==========================================
# STAGE 11: Decision status
# ==========================================

result["decision"] = np.select(
    [
        available_inventory < stock_target,
        available_inventory == stock_target
    ],
    [
        "REPLENISH",
        "AT_TARGET"
    ],
    default="ABOVE_TARGET"
)

# ABOVE_TARGET does not necessarily mean
# economically excessive inventory.


# ==========================================
# STAGE 12: Validate inventory calculations
# ==========================================

if not result[
    "stockout_probability_pct"
].between(0, 100).all():
    raise ValueError("Invalid stockout probability")

if (
    result["recommended_order_units"] < 0
).any():
    raise ValueError("Invalid order quantity")

if (
    result["stockout_risk_after_order_pct"] >
    result["stockout_probability_pct"] + 1e-8
).any():
    raise ValueError(
        "Replenishment increased stockout risk"
    )

if (
    result["stockout_risk_after_order_pct"] >
    (100 - args.service_level) + 1e-8
).any():
    raise ValueError(
        "Empirical service target not reached"
    )


# ==========================================
# STAGE 13: Print decision-support results
# ==========================================

result = result.sort_values(
    "stockout_probability_pct",
    ascending=False
)

display_columns = [
    "item_id",
    "store_id",
    "available_units",
    "point_forecast",
    "P95",
    "stockout_probability_pct",
    "recommended_stock_target",
    "recommended_order_units",
    "stockout_risk_after_order_pct",
    "decision"
]

print("\n--- INVENTORY RISK ANALYSIS ---")

print(
    result[display_columns]
    .head(20)
    .round(2)
    .to_string(index=False)
)

print("\n--- INVENTORY DECISION SUMMARY ---")

print(
    result["decision"].value_counts()
    .to_string()
)

print(
    "\nTotal available inventory:",
    result["available_units"].sum()
)

print(
    "Total recommended order units:",
    result["recommended_order_units"].sum()
)

print(
    "Total expected shortage before order:",
    round(
        result["expected_shortage_units"].sum(),
        2
    )
)

print(
    "Total expected shortage after order:",
    round(
        result[
            "expected_shortage_after_order"
        ].sum(),
        2
    )
)


# ==========================================
# STAGE 14: Save decision-support artifacts
# ==========================================

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

filename = (
    f"inventory_recommendations"
    f"_p{args.service_level}"
)

result.to_csv(
    OUTPUT_PATH / f"{filename}.csv",
    index=False
)

result.to_parquet(
    OUTPUT_PATH / f"{filename}.parquet",
    index=False
)

print("\nResults saved to:", OUTPUT_PATH)

print(
    "Inventory risk analysis completed successfully!"
)
