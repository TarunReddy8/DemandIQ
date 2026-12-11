
import argparse
from pathlib import Path
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window


# STAGE 1: Configuration

parser = argparse.ArgumentParser()
parser.add_argument("--full", action="store_true")
args = parser.parse_args()

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "silver"

OUTPUT_PATH = ROOT / "data" / (
    "gold" if args.full else "gold_pilot"
)

if not INPUT_PATH.exists():
    raise FileNotFoundError(INPUT_PATH)

if OUTPUT_PATH.exists():
    raise FileExistsError(OUTPUT_PATH)

START_DAY = 1 if args.full else 1824
OUTPUT_START_DAY = 29 if args.full else 1852
END_DAY = 1941


# STAGE 2: Initialize Spark

spark = (
    SparkSession.builder
    .appName("DemandIQ-FeatureEngineering")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "32")
    .config("spark.sql.adaptive.enabled", "true")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


try:

    # STAGE 3: Read Silver dataset

    silver = spark.read.parquet(str(INPUT_PATH))

    if args.full:
        stores = sorted([
            row["store_id"]
            for row in silver.select(
                "store_id"
            ).distinct().collect()
        ])

        if len(stores) != 10:
            raise ValueError("Expected 10 stores")

    else:
        stores = ["CA_1"]

    print("Mode:", "FULL" if args.full else "PILOT")
    print("Stores:", stores)


    for index, store in enumerate(stores):

        print(f"\nProcessing store: {store}")

        df = silver.filter(
            F.col("store_id") == store
        )

        if not args.full:
            df = df.filter(F.col("year") == 2016)

        df = df.withColumn(
            "day_index",
            F.regexp_extract(
                "d", r"^d_(\d+)$", 1
            ).cast("int")
        ).filter(
            F.col("day_index").between(
                START_DAY, END_DAY
            )
        )


        # STAGE 4: Validate historical time series

        expected_days = END_DAY - START_DAY + 1

        series_quality = df.groupBy(
            "item_id", "store_id"
        ).agg(
            F.count("*").alias("records"),
            F.countDistinct("date").alias("unique_dates"),
            F.countDistinct("day_index").alias("unique_days")
        )

        if series_quality.count() != 3049:
            raise ValueError("Unexpected product count")

        invalid_series = series_quality.filter(
            (F.col("records") != expected_days) |
            (F.col("unique_dates") != expected_days) |
            (F.col("unique_days") != expected_days)
        ).count()

        if invalid_series > 0:
            raise ValueError("Invalid historical time series")


        # STAGE 5: Define historical windows

        window_spec = Window.partitionBy(
            "item_id",
            "store_id"
        ).orderBy("date")

        window_7 = window_spec.rowsBetween(-7, -1)
        window_28 = window_spec.rowsBetween(-28, -1)


        # STAGE 6: Lag features

        for lag_days in [1, 7, 14, 28]:

            df = df.withColumn(
                f"lag_{lag_days}",
                F.lag(
                    "units_sold", lag_days
                ).over(window_spec)
            )


        # STAGE 7: Rolling statistics

        df = df.withColumn(
            "rolling_mean_7",
            F.avg("units_sold").over(window_7)
        ).withColumn(
            "rolling_mean_28",
            F.avg("units_sold").over(window_28)
        ).withColumn(
            "rolling_std_7",
            F.stddev_samp("units_sold").over(window_7)
        ).withColumn(
            "rolling_std_28",
            F.stddev_samp("units_sold").over(window_28)
        )


        # STAGE 8: Pricing features

        df = df.withColumn(
            "price_lag_7",
            F.lag("sell_price", 7).over(window_spec)
        ).withColumn(
            "price_change_pct",
            F.when(
                F.col("price_lag_7") > 0,
                (
                    (F.col("sell_price") -
                     F.col("price_lag_7"))
                    / F.col("price_lag_7")
                ) * 100
            )
        )


        # STAGE 9: Calendar features

        df = df.withColumn(
            "is_weekend",
            F.when(
                F.col("weekday").isin(
                    "Saturday", "Sunday"
                ), 1
            ).otherwise(0)
        ).withColumn(
            "is_event",
            F.when(
                F.col("event_name_1").isNotNull() |
                F.col("event_name_2").isNotNull(),
                1
            ).otherwise(0)
        ).withColumn(
            "day_of_month",
            F.dayofmonth("date")
        ).withColumn(
            "week_of_year",
            F.weekofyear("date")
        )


        # STAGE 10: State-specific SNAP feature

        df = df.withColumn(
            "snap_active",
            F.when(
                F.col("state_id") == "CA",
                F.col("snap_CA")
            ).when(
                F.col("state_id") == "TX",
                F.col("snap_TX")
            ).when(
                F.col("state_id") == "WI",
                F.col("snap_WI")
            )
        )


        # STAGE 11: Remove warm-up records

        gold = df.filter(
            F.col("day_index") >= OUTPUT_START_DAY
        )


        # STAGE 12: Write Gold dataset

        write_mode = (
            "errorifexists" if index == 0 else "append"
        )

        gold.write.mode(
            write_mode
        ).partitionBy(
            "store_id",
            "year"
        ).parquet(str(OUTPUT_PATH))

        print(f"Gold features saved for {store}")


    # STAGE 13: Validate final Gold dataset

    result = spark.read.parquet(str(OUTPUT_PATH))

    expected_rows = (
        len(stores) * 3049 *
        (END_DAY - OUTPUT_START_DAY + 1)
    )

    quality = result.agg(
        F.count("*").alias("total_rows"),
        F.count(
            F.when(F.col("lag_28").isNull(), 1)
        ).alias("missing_lag_28"),
        F.count(
            F.when(
                F.col("rolling_mean_28").isNull(), 1
            )
        ).alias("missing_rolling_mean_28")
    ).first().asDict()

    print("\n--- GOLD DATA QUALITY REPORT ---")
    print("Expected rows:", expected_rows)

    for name, value in quality.items():
        print(f"{name}: {value}")

    if (
        quality["total_rows"] != expected_rows
        or quality["missing_lag_28"] > 0
        or quality["missing_rolling_mean_28"] > 0
    ):
        raise ValueError("Gold validation failed")


    # STAGE 14: Inspect actual features

    result.filter(
        (F.col("item_id") == "HOBBIES_1_001") &
        (F.col("store_id") == "CA_1")
    ).select(
        "item_id",
        "date",
        "units_sold",
        "lag_1",
        "lag_7",
        "lag_14",
        "lag_28",
        F.round("rolling_mean_7", 2).alias(
            "rolling_mean_7"
        ),
        F.round("rolling_mean_28", 2).alias(
            "rolling_mean_28"
        )
    ).orderBy(
        F.col("date").desc()
    ).show(10, truncate=False)

    print("Total columns:", len(result.columns))
    print("Gold dataset saved to:", OUTPUT_PATH)
    print("Feature engineering completed successfully!")


finally:
    spark.stop()
