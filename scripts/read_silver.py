from pyspark.sql import SparkSession

spark = (
    SparkSession.builder
    .appName("DemandIQ-Read-Silver")
    .master("local[2]")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")

try:
    silver = spark.read.parquet(
        "data/silver_demo_active"
    )

    print("\n--- SILVER DATASET SCHEMA ---")
    silver.printSchema()

    print("\n--- ACTUAL SILVER RECORDS ---")

    silver.select(
        "item_id",
        "store_id",
        "date",
        "weekday",
        "sell_price",
        "is_available",
        "units_sold"
    ).orderBy(
        "item_id",
        "date"
    ).show(14, truncate=False)

    print("Total rows:", silver.count())
    print("Total columns:", len(silver.columns))

finally:
    spark.stop()