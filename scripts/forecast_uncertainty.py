
from pathlib import Path

import numpy as np
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ==========================================
# STAGE 1: Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SILVER_PATH = ROOT / "data" / "silver"

FORECAST_PATH = (
    ROOT / "artifacts" / "final_forecast"
)

OUTPUT_PATH = (
    ROOT / "artifacts" / "forecast_uncertainty"
)

HORIZON = 28
LAST_DAY = 1941

HISTORICAL_RESIDUALS = 24
TOTAL_BLOCKS = 26

N_SIMULATIONS = 2000
BATCH_SIZE = 512

EXPECTED_SERIES = 30490

FIRST_DAY = (
    LAST_DAY - TOTAL_BLOCKS * HORIZON + 1
)

STORES = [
    "CA_1", "CA_2", "CA_3", "CA_4",
    "TX_1", "TX_2", "TX_3",
    "WI_1", "WI_2", "WI_3"
]

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_PATH}"
    )

rng = np.random.default_rng(42)


# ==========================================
# STAGE 2: Initialize Spark
# ==========================================

spark = (
    SparkSession.builder
    .appName("DemandIQ-Uncertainty")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "32")
    .config(
        "spark.sql.execution.arrow.pyspark.enabled",
        "true"
    )
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


# ==========================================
# STAGE 3: Monte Carlo simulation function
# ==========================================

def simulate_demand(point_forecast, residuals):

    n_series = len(point_forecast)

    quantiles = np.empty(
        (n_series, 3),
        dtype=np.float64
    )

    simulated_means = np.empty(
        n_series,
        dtype=np.float64
    )

    for start in range(
        0, n_series, BATCH_SIZE
    ):

        end = min(
            start + BATCH_SIZE,
            n_series
        )

        batch_residuals = residuals[start:end]

        # Randomly sample historical errors
        # with replacement.

        indices = rng.integers(
            low=0,
            high=batch_residuals.shape[1],
            size=(
                end - start,
                N_SIMULATIONS
            )
        )

        sampled_errors = np.take_along_axis(
            batch_residuals,
            indices,
            axis=1
        )

        # Add errors to the point forecast.
        # Demand cannot be negative.

        simulations = np.maximum(
            point_forecast[start:end, None]
            + sampled_errors,
            0
        )

        quantiles[start:end] = np.quantile(
            simulations,
            [0.50, 0.90, 0.95],
            axis=1,
            method="inverted_cdf"
        ).T

        simulated_means[start:end] = (
            simulations.mean(axis=1)
        )

    return quantiles, simulated_means


# ==========================================
# STAGE 4: Process historical sales
# ==========================================

future_results = []
calibration_results = []
residual_results = []

try:

    silver = (
        spark.read.parquet(str(SILVER_PATH))
        .filter(F.col("year") >= 2014)
        .withColumn(
            "day_index",
            F.regexp_extract(
                "d", r"^d_(\d+)$", 1
            ).cast("int")
        )
        .filter(
            F.col("day_index").between(
                FIRST_DAY, LAST_DAY
            )
        )
    )

    saved_forecasts = spark.read.parquet(
        str(
            FORECAST_PATH /
            "future_predictions"
        )
    )

    for store in STORES:

        print("\n" + "=" * 55)
        print("PROCESSING STORE:", store)
        print("=" * 55)

        # ==================================
        # STAGE 5: Build 28-day sales blocks
        # ==================================

        blocks = (
            silver.filter(
                F.col("store_id") == store
            )
            .withColumn(
                "block",
                F.floor(
                    (
                        F.lit(LAST_DAY) -
                        F.col("day_index")
                    ) / HORIZON
                ).cast("int")
            )
            .groupBy(
                "item_id",
                "store_id",
                "block"
            )
            .agg(
                F.sum("units_sold").alias(
                    "total_sales"
                ),
                F.count("*").alias(
                    "records"
                ),
                F.countDistinct(
                    "day_index"
                ).alias("unique_days"),
                F.count("units_sold").alias(
                    "valid_sales"
                )
            )
        )

        pdf = blocks.toPandas()

        # Validate all historical periods

        if len(pdf) != 3049 * TOTAL_BLOCKS:
            raise ValueError(
                f"Unexpected block count: {store}"
            )

        if (
            (pdf["records"] != HORIZON).any()
            or
            (pdf["unique_days"] != HORIZON).any()
            or
            (pdf["valid_sales"] != HORIZON).any()
        ):
            raise ValueError(
                f"Invalid historical blocks: {store}"
            )

        # Convert blocks into separate columns

        history = pdf.pivot(
            index=["item_id", "store_id"],
            columns="block",
            values="total_sales"
        ).reindex(
            columns=range(TOTAL_BLOCKS)
        ).sort_index()

        if history.isna().any().any():
            raise ValueError(
                f"Missing historical sales: {store}"
            )

        sales = history.to_numpy(
            dtype=np.float64
        )

        keys = history.index.to_frame(
            index=False
        )


        # ==================================
        # STAGE 6: Historical forecast errors
        # ==================================

        # Block 0: latest known 28 days
        # Block 1: previous 28 days
        # Block 2: 28 days before block 1
        # etc.

        # residual = actual - forecast

        residuals = (
            sales[:, :-1] -
            sales[:, 1:]
        )


        # ==================================
        # STAGE 7: Retrospective calibration
        # ==================================

        # Predict block 0 using block 1.
        # Do not use block 0 errors to build
        # its own predictive distribution.

        test_point = sales[:, 1]

        test_actual = sales[:, 0]

        calibration_errors = residuals[
            :, 1:25
        ]

        test_q, test_mean = simulate_demand(
            test_point,
            calibration_errors
        )

        calibration = keys.copy()

        calibration["actual_units"] = (
            test_actual
        )

        calibration["point_forecast"] = (
            test_point
        )

        calibration["P50"] = test_q[:, 0]
        calibration["P90"] = test_q[:, 1]
        calibration["P95"] = test_q[:, 2]

        calibration["covered_P50"] = (
            test_actual <= test_q[:, 0]
        )

        calibration["covered_P90"] = (
            test_actual <= test_q[:, 1]
        )

        calibration["covered_P95"] = (
            test_actual <= test_q[:, 2]
        )

        calibration_results.append(
            calibration
        )


        # ==================================
        # STAGE 8: Future point forecasts
        # ==================================

        point = sales[:, 0]

        # Cross-check against existing
        # saved point forecast artifacts.

        saved = (
            saved_forecasts.filter(
                F.col("store_id") == store
            )
            .groupBy("item_id", "store_id")
            .agg(
                F.sum("predicted_units").alias(
                    "saved_point_forecast"
                ),
                F.count("*").alias(
                    "forecast_records"
                )
            )
        ).toPandas()

        check = keys.copy()
        check["point_forecast"] = point

        check = check.merge(
            saved,
            on=["item_id", "store_id"],
            how="left",
            validate="one_to_one"
        )

        if (
            len(saved) != len(keys)
            or
            (check["forecast_records"]
             != HORIZON).any()
            or
            not np.allclose(
                check["point_forecast"],
                check["saved_point_forecast"]
            )
        ):
            raise ValueError(
                f"Point forecast mismatch: {store}"
            )


        # ==================================
        # STAGE 9: Future Monte Carlo simulation
        # ==================================

        future_errors = residuals[:, :24]

        future_q, future_mean = simulate_demand(
            point,
            future_errors
        )

        result = keys.copy()

        result["forecast_start"] = "2016-05-23"
        result["forecast_end"] = "2016-06-19"

        result["point_forecast"] = point

        result["simulated_mean"] = future_mean

        result["P50"] = future_q[:, 0]
        result["P90"] = future_q[:, 1]
        result["P95"] = future_q[:, 2]

        result["simulations"] = N_SIMULATIONS

        result["historical_residuals"] = (
            HISTORICAL_RESIDUALS
        )

        # Additional inventory relative
        # to the point forecast.

        result["safety_stock_P90"] = (
            np.maximum(
                np.ceil(result["P90"] - point),
                0
            ).astype(int)
        )

        result["safety_stock_P95"] = (
            np.maximum(
                np.ceil(result["P95"] - point),
                0
            ).astype(int)
        )

        future_results.append(result)


        # ==================================
        # STAGE 10: Preserve residual samples
        # ==================================

        residual_data = keys.copy()

        for i in range(
            HISTORICAL_RESIDUALS
        ):

            residual_data[
                f"residual_{i + 1:02d}"
            ] = future_errors[:, i]

        residual_results.append(
            residual_data
        )

        print("Product-store series:", len(result))

        print(
            "Future simulations:",
            len(result) * N_SIMULATIONS
        )

        print(f"Store {store} completed.")


finally:

    spark.stop()


# ==========================================
# STAGE 11: Combine and validate results
# ==========================================

future = pd.concat(
    future_results,
    ignore_index=True
)

calibration = pd.concat(
    calibration_results,
    ignore_index=True
)

residual_pool = pd.concat(
    residual_results,
    ignore_index=True
)

if len(future) != EXPECTED_SERIES:
    raise ValueError(
        "Unexpected number of forecast series"
    )

if future.duplicated(
    ["item_id", "store_id"]
).any():
    raise ValueError("Duplicate forecast series")

if not np.isfinite(
    future[
        ["point_forecast", "P50", "P90", "P95"]
    ].to_numpy()
).all():
    raise ValueError("Invalid forecast values")

if (
    (future["P50"] > future["P90"]).any()
    or
    (future["P90"] > future["P95"]).any()
    or
    (future["P50"] < 0).any()
):
    raise ValueError("Invalid forecast quantiles")


# ==========================================
# STAGE 12: Evaluate percentile coverage
# ==========================================

print("\n--- HISTORICAL QUANTILE COVERAGE ---")

coverage = []

for q in [50, 90, 95]:

    observed = (
        calibration[
            f"covered_P{q}"
        ].mean() * 100
    )

    coverage.append({
        "quantile": f"P{q}",
        "nominal_coverage_pct": q,
        "observed_coverage_pct": observed,
        "evaluated_series": len(calibration)
    })

    print(
        f"P{q} | Target: {q}% | "
        f"Observed: {observed:.2f}%"
    )

coverage_df = pd.DataFrame(coverage)


# ==========================================
# STAGE 13: Inspect actual product forecast
# ==========================================

sample = future[
    (future["item_id"] == "HOBBIES_1_001")
    &
    (future["store_id"] == "CA_1")
]

print("\n--- SAMPLE PROBABILISTIC FORECAST ---")

print(
    sample[
        [
            "item_id",
            "store_id",
            "point_forecast",
            "simulated_mean",
            "P50",
            "P90",
            "P95",
            "safety_stock_P95"
        ]
    ].round(2).to_string(index=False)
)


# ==========================================
# STAGE 14: Save results
# ==========================================

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=False
)

future.to_csv(
    OUTPUT_PATH / "probabilistic_forecasts.csv",
    index=False
)

future.to_parquet(
    OUTPUT_PATH / "probabilistic_forecasts.parquet",
    index=False
)

calibration.to_csv(
    OUTPUT_PATH / "historical_calibration.csv",
    index=False
)

coverage_df.to_csv(
    OUTPUT_PATH / "quantile_coverage.csv",
    index=False
)

residual_pool.to_parquet(
    OUTPUT_PATH / "residual_pool.parquet",
    index=False
)

print("\n--- FINAL SIMULATION SUMMARY ---")

print("Product-store combinations:", len(future))

print(
    "Future demand simulations:",
    len(future) * N_SIMULATIONS
)

print(
    "Historical evaluation simulations:",
    len(calibration) * N_SIMULATIONS
)

print(
    "Total point forecast:",
    future["point_forecast"].sum()
)

print("Results saved to:", OUTPUT_PATH)

print(
    "Probabilistic forecasting completed successfully!"
)
