
from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pathlib import Path


# ==========================================
# STAGE 1: Initialize Spark
# ==========================================

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "raw"
)

spark = (
    SparkSession.builder
    .appName("DemandIQ-ETL-Demo")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "8")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:

    # ==========================================
    # STAGE 2: Load all three datasets
    # ==========================================

    sales = spark.read.csv(
        str(DATA_PATH / "sales_train_evaluation.csv"),
        header=True
    )

    calendar = spark.read.csv(
        str(DATA_PATH / "calendar.csv"),
        header=True,
        inferSchema=True
    )

    prices = spark.read.csv(
        str(DATA_PATH / "sell_prices.csv"),
        header=True,
        inferSchema=True
    )

    # Select the same products from previous execution
    selected_products = [
        "HOBBIES_1_001",
        "HOBBIES_1_002"
    ]

    selected_store = "CA_1"

    sample_prices = prices.filter(
        (F.col("store_id") == selected_store) &
        (F.col("item_id").isin(selected_products))
    ).cache()


    # ==========================================
    # STAGE 3: Verify product availability (NEW)
    # ==========================================

    print("\n--- PRODUCT AVAILABILITY ---")

    sample_prices.groupBy(
        "item_id",
        "store_id"
    ).agg(
        F.min("wm_yr_wk").alias(
            "first_available_week"
        ),
        F.max("wm_yr_wk").alias(
            "last_available_week"
        ),
        F.countDistinct("wm_yr_wk").alias(
            "available_weeks"
        )
    ).show(truncate=False)

    # Verify whether prices exist in the first week

    print("\n--- PRICE RECORDS IN WEEK 11101 ---")

    sample_prices.filter(
        F.col("wm_yr_wk") == 11101
    ).show(truncate=False)


    # ==========================================
    # STAGE 4: Select historical sales (UPDATED)
    # ==========================================

    # Last seven historical days:
    # May 16 to May 22, 2016

    day_columns = [
        f"d_{i}" for i in range(1935, 1942)
    ]

    sample = (
        sales.filter(
            (F.col("store_id") == selected_store) &
            (F.col("item_id").isin(selected_products))
        )
        .select(
            "item_id",
            "store_id",
            "dept_id",
            "cat_id",
            "state_id",
            *[
                F.col(c).cast("int").alias(c)
                for c in day_columns
            ]
        )
        .cache()
    )

    print("\n--- ORIGINAL WIDE FORMAT ---")

    sample.show(truncate=False)

    original_rows = sample.count()

    print("Rows before unpivot:", original_rows)

    if original_rows != 2:
        raise ValueError(
            "Expected exactly two product-store records."
        )


    # ==========================================
    # STAGE 5: Unpivot historical sales
    # ==========================================

    sales_long = sample.unpivot(
        ids=[
            "item_id",
            "store_id",
            "dept_id",
            "cat_id",
            "state_id"
        ],
        values=day_columns,
        variableColumnName="d",
        valueColumnName="units_sold"
    )

    print("\n--- LONG FORMAT ---")

    sales_long.show(14, truncate=False)

    print("Rows after unpivot:", sales_long.count())


    # ==========================================
    # STAGE 6: Join calendar dataset
    # ==========================================

    sales_calendar = sales_long.join(
        calendar,
        on="d",
        how="left"
    )

    print("\n--- AFTER CALENDAR JOIN ---")

    sales_calendar.select(
        "item_id",
        "store_id",
        "d",
        "date",
        "wm_yr_wk",
        "weekday",
        "units_sold"
    ).show(14, truncate=False)


    # ==========================================
    # STAGE 7: Join selling prices
    # ==========================================

    silver = sales_calendar.join(
        sample_prices,
        on=[
            "item_id",
            "store_id",
            "wm_yr_wk"
        ],
        how="left"
    ).withColumn(
        "date",
        F.to_date("date")
    )


    # ==========================================
    # STAGE 8: Product availability feature (NEW)
    # ==========================================

    silver = silver.withColumn(
        "is_available",
        F.when(
            F.col("sell_price").isNotNull(),
            1
        ).otherwise(0)
    ).cache()

    print("\n--- FINAL SILVER DATASET ---")

    silver.select(
        "item_id",
        "store_id",
        "d",
        "date",
        "weekday",
        "wm_yr_wk",
        "sell_price",
        "is_available",
        "units_sold"
    ).orderBy(
        "item_id",
        "store_id",
        "date"
    ).show(14, truncate=False)


    # ==========================================
    # STAGE 9: Validate transformed dataset
    # ==========================================

    print("\n--- VALIDATION ---")

    expected_rows = original_rows * len(day_columns)
    actual_rows = silver.count()

    missing_dates = silver.filter(
        F.col("date").isNull()
    ).count()

    missing_prices = silver.filter(
        F.col("sell_price").isNull()
    ).count()

    missing_sales = silver.filter(
        F.col("units_sold").isNull()
    ).count()

    invalid_sales = silver.filter(
        F.col("units_sold") < 0
    ).count()

    inconsistent_records = silver.filter(
        (F.col("units_sold") > 0) &
        (F.col("sell_price").isNull())
    ).count()

    print("Expected rows:", expected_rows)
    print("Actual rows:", actual_rows)
    print("Missing dates:", missing_dates)
    print("Missing prices:", missing_prices)
    print("Missing sales:", missing_sales)
    print("Negative sales:", invalid_sales)

    print(
        "Positive sales with missing prices:",
        inconsistent_records
    )

    if (
        actual_rows != expected_rows
        or missing_dates > 0
        or missing_sales > 0
        or invalid_sales > 0
        or inconsistent_records > 0
    ):
        raise ValueError(
            "Data validation failed. Investigate before saving."
        )

    print("\n--- AVAILABILITY SUMMARY ---")

    silver.groupBy(
        "is_available"
    ).agg(
        F.count("*").alias("total_records"),
        F.sum("units_sold").alias("total_units_sold")
    ).show()


    # ==========================================
    # STAGE 10: Save Silver dataset (UPDATED)
    # ==========================================

    OUTPUT_PATH = (
        DATA_PATH.parent / "silver_demo_active"
    )

    silver.write.mode("overwrite").parquet(
        str(OUTPUT_PATH)
    )

    print("\nSilver dataset saved to:", OUTPUT_PATH)

    print("\nETL completed successfully!")

    sample.unpersist()
    sample_prices.unpersist()
    silver.unpersist()

finally:
    spark.stop()
