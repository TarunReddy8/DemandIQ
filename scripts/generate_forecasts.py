
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ==========================================
# STAGE 1: Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

SILVER_PATH = ROOT / "data" / "silver"

CALENDAR_PATH = (
    ROOT / "data" / "raw" / "calendar.csv"
)

OUTPUT_PATH = (
    ROOT / "artifacts" / "final_forecast"
)

EXPECTED_SERIES = 30490
HORIZON = 28

EXPECTED_ROWS = EXPECTED_SERIES * HORIZON

KEYS = ["item_id", "store_id"]

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_PATH}"
    )


# ==========================================
# STAGE 2: Initialize Spark
# ==========================================

spark = (
    SparkSession.builder
    .appName("DemandIQ-FinalForecast")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "32")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:

    # ======================================
    # STAGE 3: Read Silver historical sales
    # ======================================

    silver = (
        spark.read.parquet(str(SILVER_PATH))
        .filter(F.col("year") == 2016)
        .withColumn(
            "day_index",
            F.regexp_extract(
                "d", r"^d_(\d+)$", 1
            ).cast("int")
        )
        .select(
            "item_id",
            "store_id",
            "day_index",
            "units_sold"
        )
    )

    calendar = (
        spark.read.csv(
            str(CALENDAR_PATH),
            header=True,
            inferSchema=True
        )
        .withColumn(
            "day_index",
            F.regexp_extract(
                "d", r"^d_(\d+)$", 1
            ).cast("int")
        )
        .withColumn(
            "date", F.to_date("date")
        )
        .select(
            "day_index",
            "date",
            "weekday",
            "wm_yr_wk"
        )
    )


    # ======================================
    # STAGE 4: Define forecasting function
    # ======================================

    def generate_forecast(origin):

        print(f"\nForecast origin: d_{origin}")

        history = silver.filter(
            F.col("day_index").between(
                origin - 27,
                origin
            )
        )

        # Calculate the mean independently
        # for each product-store combination

        product_means = history.groupBy(
            *KEYS
        ).agg(
            F.avg("units_sold").alias(
                "predicted_units"
            ),
            F.count("*").alias(
                "history_records"
            ),
            F.countDistinct("day_index").alias(
                "unique_days"
            ),
            F.count("units_sold").alias(
                "valid_sales_records"
            ),
            F.min("units_sold").alias(
                "minimum_sales"
            )
        )

        # Validate historical records

        series_count = product_means.count()

        invalid_series = product_means.filter(
            (F.col("history_records") != 28) |
            (F.col("unique_days") != 28) |
            (F.col("valid_sales_records") != 28) |
            (F.col("minimum_sales") < 0)
        ).count()

        print("Product-store series:", series_count)
        print("Invalid series:", invalid_series)

        if (
            series_count != EXPECTED_SERIES
            or invalid_series > 0
        ):
            raise ValueError(
                "Historical series validation failed"
            )

        # Seasonal naive prediction:
        # Shift each historical record forward
        # by exactly 28 days.

        seasonal = history.select(
            *KEYS,
            (
                F.col("day_index") + 28
            ).alias("day_index"),
            F.col("units_sold").cast("double").alias(
                "seasonal_naive"
            )
        )

        future_calendar = calendar.filter(
            F.col("day_index").between(
                origin + 1,
                origin + HORIZON
            )
        )

        calendar_quality = future_calendar.agg(
            F.count("*").alias("rows"),
            F.countDistinct("day_index").alias("days"),
            F.countDistinct("date").alias("dates")
        ).first()

        if any(
            calendar_quality[c] != HORIZON
            for c in ["rows", "days", "dates"]
        ):
            raise ValueError("Invalid forecast calendar")

        # Join the product mean with every
        # corresponding future date.

        forecast = seasonal.join(
            product_means.select(
                *KEYS,
                "predicted_units"
            ),
            on=KEYS,
            how="inner"
        ).join(
            F.broadcast(future_calendar),
            on="day_index",
            how="inner"
        )

        forecast = forecast.withColumn(
            "forecast_origin",
            F.lit(origin)
        ).withColumn(
            "forecast_horizon",
            F.col("day_index") - origin
        ).withColumn(
            "model",
            F.lit("Fixed_Origin_Mean")
        )

        return forecast


    # ======================================
    # STAGE 5: Retrospective evaluation
    # ======================================

    print("\n--- FINAL HISTORICAL EVALUATION ---")

    test_forecast = generate_forecast(
        origin=1913
    )

    actual_sales = silver.filter(
        F.col("day_index").between(
            1914, 1941
        )
    ).select(
        *KEYS,
        "day_index",
        F.col("units_sold").alias(
            "actual_units"
        )
    )

    evaluated = test_forecast.join(
        actual_sales,
        on=KEYS + ["day_index"],
        how="left"
    )

    OUTPUT_PATH.mkdir(
        parents=True,
        exist_ok=False
    )

    TEST_PATH = (
        OUTPUT_PATH / "test_predictions"
    )

    evaluated.write.mode(
        "errorifexists"
    ).partitionBy(
        "store_id"
    ).parquet(str(TEST_PATH))

    evaluated = spark.read.parquet(
        str(TEST_PATH)
    )

    quality = evaluated.agg(
        F.count("*").alias("total_rows"),
        F.count("actual_units").alias("actual_rows"),
        F.count("predicted_units").alias("forecast_rows")
    ).first()

    print("Expected test rows:", EXPECTED_ROWS)
    print("Actual test rows:", quality["total_rows"])

    if any(
        quality[c] != EXPECTED_ROWS
        for c in [
            "total_rows",
            "actual_rows",
            "forecast_rows"
        ]
    ):
        raise ValueError(
            "Test prediction validation failed"
        )


    # ======================================
    # STAGE 6: Calculate evaluation metrics
    # ======================================

    metric_data = evaluated.selectExpr(
        "store_id",
        "actual_units",
        """
        stack(
            2,
            'Fixed_Origin_Mean', predicted_units,
            'Seasonal_Naive', seasonal_naive
        ) as (model, forecast)
        """
    )

    def calculate_metrics(df, grouping):

        error = (
            F.col("forecast") -
            F.col("actual_units")
        )

        metrics = df.groupBy(
            *grouping
        ).agg(
            F.count("*").alias("records"),

            F.avg(
                F.abs(error)
            ).alias("MAE"),

            F.sqrt(
                F.avg(F.pow(error, 2))
            ).alias("RMSE"),

            F.sum(
                F.abs(error)
            ).alias("absolute_error"),

            F.sum(
                "actual_units"
            ).alias("actual_total"),

            F.avg(error).alias("BIAS")
        )

        return metrics.withColumn(
            "WAPE",
            F.when(
                F.col("actual_total") > 0,
                100 *
                F.col("absolute_error") /
                F.col("actual_total")
            )
        )

    overall_metrics = calculate_metrics(
        metric_data,
        ["model"]
    )

    store_metrics = calculate_metrics(
        metric_data,
        ["store_id", "model"]
    )

    print("\n--- FINAL OVERALL TEST METRICS ---")

    overall_metrics.select(
        "model",
        "records",
        "MAE",
        "RMSE",
        "WAPE",
        "BIAS"
    ).show(truncate=False)

    overall_metrics.toPandas().to_csv(
        OUTPUT_PATH / "test_metrics.csv",
        index=False
    )

    store_metrics.toPandas().to_csv(
        OUTPUT_PATH / "store_test_metrics.csv",
        index=False
    )


    # ======================================
    # STAGE 7: Generate future forecasts
    # ======================================

    print("\n--- FUTURE DEMAND FORECASTING ---")

    future = generate_forecast(
        origin=1941
    )

    FUTURE_PATH = (
        OUTPUT_PATH / "future_predictions"
    )

    future.write.mode(
        "errorifexists"
    ).partitionBy(
        "store_id"
    ).parquet(str(FUTURE_PATH))

    future = spark.read.parquet(
        str(FUTURE_PATH)
    )


    # ======================================
    # STAGE 8: Validate future predictions
    # ======================================

    future_quality = future.agg(
        F.count("*").alias("total_rows"),
        F.count("predicted_units").alias("valid_rows"),
        F.min("date").alias("start_date"),
        F.max("date").alias("end_date")
    ).first()

    print("\n--- FORECAST QUALITY REPORT ---")

    for name, value in future_quality.asDict().items():
        print(f"{name}: {value}")

    if (
        future_quality["total_rows"] != EXPECTED_ROWS
        or future_quality["valid_rows"] != EXPECTED_ROWS
    ):
        raise ValueError(
            "Future forecast validation failed"
        )


    # ======================================
    # STAGE 9: Inspect sample predictions
    # ======================================

    print("\n--- SAMPLE FUTURE FORECAST ---")

    future.filter(
        (F.col("item_id") == "HOBBIES_1_001") &
        (F.col("store_id") == "CA_1")
    ).select(
        "item_id",
        "store_id",
        "date",
        "forecast_horizon",
        F.round("predicted_units", 4).alias(
            "predicted_units"
        )
    ).orderBy(
        "date"
    ).show(28, truncate=False)


    # ======================================
    # STAGE 10: Aggregate future forecasts
    # ======================================

    store_forecast = future.groupBy(
        "store_id"
    ).agg(
        F.countDistinct("item_id").alias(
            "total_products"
        ),
        F.sum("predicted_units").alias(
            "forecast_28day_units"
        )
    ).orderBy("store_id")

    print("\n--- 28-DAY FORECAST BY STORE ---")

    store_forecast.show(truncate=False)

    store_forecast.toPandas().to_csv(
        OUTPUT_PATH / "store_forecast_summary.csv",
        index=False
    )

    print("\n--- TOTAL FORECASTED DEMAND ---")

    future.agg(
        F.sum("predicted_units").alias(
            "total_forecasted_units"
        )
    ).show(truncate=False)

    print("\nForecasts saved to:", OUTPUT_PATH)

    print("Demand forecasting completed successfully!")

finally:

    spark.stop()
