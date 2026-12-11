
import argparse
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ==========================================
# STAGE 1: Configure execution mode
# ==========================================

parser = argparse.ArgumentParser()

parser.add_argument(
    "--full",
    action="store_true",
    help="Process the complete M5 dataset"
)

args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw"

if args.full:
    START_DAY = 1
    END_DAY = 1941
    EXPECTED_SERIES = 30490
    OUTPUT_PATH = ROOT / "data" / "silver"
else:
    START_DAY = 1852
    END_DAY = 1941
    EXPECTED_SERIES = 3049
    OUTPUT_PATH = ROOT / "data" / "silver_pilot"

BATCH_DAYS = 180

if OUTPUT_PATH.exists():
    raise FileExistsError(
        f"Output already exists: {OUTPUT_PATH}"
    )


# ==========================================
# STAGE 2: Initialize Spark
# ==========================================

spark = (
    SparkSession.builder
    .appName("DemandIQ-ETL")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "32")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:

    # ======================================
    # STAGE 3: Read raw datasets
    # ======================================

    sales = spark.read.csv(
        str(DATA_PATH / "sales_train_evaluation.csv"),
        header=True
    )

    calendar = spark.read.csv(
        str(DATA_PATH / "calendar.csv"),
        header=True,
        inferSchema=True
    ).withColumn(
        "date", F.to_date("date")
    )

    prices = spark.read.csv(
        str(DATA_PATH / "sell_prices.csv"),
        header=True
    ).select(
        "item_id",
        "store_id",
        F.col("wm_yr_wk").cast("int").alias("wm_yr_wk"),
        F.col("sell_price").cast("double").alias("sell_price")
    )

    # Pilot: process only California store CA_1
    if not args.full:
        sales = sales.filter(
            F.col("store_id") == "CA_1"
        )

        prices = prices.filter(
            F.col("store_id") == "CA_1"
        )

    print("\n--- EXECUTION CONFIGURATION ---")

    print("Mode:", "FULL" if args.full else "PILOT")
    print("Start day:", START_DAY)
    print("End day:", END_DAY)

    # Validate product-store combinations
    source_stats = sales.agg(
        F.count("*").alias("rows"),
        F.countDistinct(
            "item_id", "store_id"
        ).alias("unique_series")
    ).first()

    source_rows = source_stats["rows"]

    print("Product-store records:", source_rows)

    if (
        source_rows != EXPECTED_SERIES
        or source_stats["unique_series"] != source_rows
    ):
        raise ValueError(
            "Unexpected or duplicate product-store records"
        )

    expected_rows = source_rows * (
        END_DAY - START_DAY + 1
    )

    print("Expected transformed rows:", expected_rows)


    # ======================================
    # STAGE 4: Process historical day batches
    # ======================================

    for batch_start in range(
        START_DAY,
        END_DAY + 1,
        BATCH_DAYS
    ):

        batch_end = min(
            batch_start + BATCH_DAYS - 1,
            END_DAY
        )

        print(
            f"\nProcessing d_{batch_start}"
            f" to d_{batch_end}"
        )

        day_columns = [
            f"d_{i}"
            for i in range(batch_start, batch_end + 1)
        ]

        id_columns = [
            "item_id",
            "store_id",
            "dept_id",
            "cat_id",
            "state_id"
        ]

        selected_sales = sales.select(
            *id_columns,
            *[
                F.col(c).cast("int").alias(c)
                for c in day_columns
            ]
        )


        # ==================================
        # STAGE 5: Wide-to-long transformation
        # ==================================

        sales_long = selected_sales.unpivot(
            ids=id_columns,
            values=day_columns,
            variableColumnName="d",
            valueColumnName="units_sold"
        )


        # ==================================
        # STAGE 6: Calendar JOIN
        # ==================================

        batch_calendar = calendar.filter(
            F.col("d").isin(day_columns)
        )

        sales_calendar = sales_long.join(
            F.broadcast(batch_calendar),
            on="d",
            how="left"
        )


        # ==================================
        # STAGE 7: Selling price JOIN
        # ==================================

        week_range = batch_calendar.agg(
            F.min("wm_yr_wk").alias("first_week"),
            F.max("wm_yr_wk").alias("last_week")
        ).first()

        batch_prices = prices.filter(
            F.col("wm_yr_wk").between(
                week_range["first_week"],
                week_range["last_week"]
            )
        )

        silver = sales_calendar.join(
            batch_prices,
            on=[
                "item_id",
                "store_id",
                "wm_yr_wk"
            ],
            how="left"
        )


        # ==================================
        # STAGE 8: Availability indicator
        # ==================================

        silver = silver.withColumn(
            "is_available",
            F.when(
                F.col("sell_price").isNotNull(), 1
            ).otherwise(0)
        )


        # ==================================
        # STAGE 9: Save Silver batch
        # ==================================

        write_mode = (
            "errorifexists"
            if batch_start == START_DAY
            else "append"
        )

        silver.write.mode(
            write_mode
        ).partitionBy(
            "store_id",
            "year"
        ).parquet(
            str(OUTPUT_PATH)
        )

        print(
            f"Batch d_{batch_start}"
            f" to d_{batch_end} saved."
        )


    # ======================================
    # STAGE 10: Read and validate stored data
    # ======================================

    result = spark.read.parquet(
        str(OUTPUT_PATH)
    )

    quality = result.agg(

        F.count("*").alias("total_rows"),

        F.count(
            F.when(F.col("date").isNull(), 1)
        ).alias("missing_dates"),

        F.count(
            F.when(F.col("sell_price").isNull(), 1)
        ).alias("missing_prices"),

        F.count(
            F.when(F.col("units_sold").isNull(), 1)
        ).alias("missing_sales"),

        F.count(
            F.when(F.col("units_sold") < 0, 1)
        ).alias("negative_sales"),

        F.count(
            F.when(F.col("sell_price") <= 0, 1)
        ).alias("invalid_prices"),

        F.count(
            F.when(
                (F.col("units_sold") > 0) &
                (F.col("sell_price").isNull()),
                1
            )
        ).alias("inconsistent_records")

    ).first().asDict()

    print("\n--- DATA QUALITY REPORT ---")

    for name, value in quality.items():
        print(f"{name}: {value}")

    print("Expected rows:", expected_rows)

    if (
        quality["total_rows"] != expected_rows
        or quality["missing_dates"] > 0
        or quality["missing_sales"] > 0
        or quality["negative_sales"] > 0
        or quality["invalid_prices"] > 0
        or quality["inconsistent_records"] > 0
    ):
        raise ValueError(
            "Silver dataset validation failed"
        )

    print("\n--- SAMPLE SILVER RECORDS ---")

    result.select(
        "item_id",
        "store_id",
        "date",
        "sell_price",
        "is_available",
        "units_sold"
    ).show(10, truncate=False)

    print("\n--- AVAILABILITY SUMMARY ---")

    result.groupBy(
        "is_available"
    ).agg(
        F.count("*").alias("records"),
        F.sum("units_sold").alias("total_units")
    ).show()

    print("\nSilver dataset saved to:", OUTPUT_PATH)
    print("ETL completed successfully!")

finally:
    spark.stop()
