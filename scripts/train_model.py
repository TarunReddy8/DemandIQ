
from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.regression import GBTRegressor


# ==========================================
# STAGE 1: Configure paths
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "gold_pilot"

MODEL_PATH = ROOT / "artifacts" / "gbt_pilot"

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        "Run feature_engineering.py first."
    )

if MODEL_PATH.exists():
    raise FileExistsError(
        f"Model already exists: {MODEL_PATH}"
    )


# ==========================================
# STAGE 2: Initialize Spark
# ==========================================

spark = (
    SparkSession.builder
    .appName("DemandIQ-ModelTraining")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "16")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


try:

    # ======================================
    # STAGE 3: Load Gold dataset
    # ======================================

    gold = spark.read.parquet(str(INPUT_PATH))

    print("\n--- GOLD DATASET ---")
    print("Total rows:", gold.count())
    print("Total columns:", len(gold.columns))


    # ======================================
    # STAGE 4: Feature selection
    # ======================================

    numeric_features = [
        "lag_28",
        "wday",
        "month",
        "day_of_month",
        "week_of_year",
        "is_weekend",
        "is_event",
        "snap_active"
    ]

    target = "units_sold"

    dataset = gold.select(
        "item_id",
        "store_id",
        "dept_id",
        "date",
        "day_index",
        *numeric_features,
        F.col(target).cast("double").alias("label")
    )

    required_columns = (
        numeric_features + ["label", "dept_id"]
    )

    invalid_condition = F.lit(False)

    for column in required_columns:
        invalid_condition = (
            invalid_condition |
            F.col(column).isNull()
        )

    invalid_rows = dataset.filter(
        invalid_condition
    ).count()

    if invalid_rows > 0:
        raise ValueError(
            f"Invalid feature rows: {invalid_rows}"
        )

    print("\n--- SELECTED FEATURES ---")

    for feature in numeric_features:
        print(feature)

    print("Categorical feature: dept_id")
    print("Target variable:", target)


    # ======================================
    # STAGE 5: Chronological splitting
    # ======================================

    train = dataset.filter(
        F.col("day_index").between(1852, 1885)
    ).cache()

    validation = dataset.filter(
        F.col("day_index").between(1886, 1913)
    ).cache()

    test = dataset.filter(
        F.col("day_index").between(1914, 1941)
    ).cache()

    print("\n--- DATASET SPLIT ---")

    train_count = train.count()
    validation_count = validation.count()
    test_count = test.count()

    print("Training records:", train_count)
    print("Validation records:", validation_count)
    print("Testing records:", test_count)

    if (
        train_count != 103666
        or validation_count != 85372
        or test_count != 85372
    ):
        raise ValueError("Unexpected split sizes")


    # ======================================
    # STAGE 6: Evaluation function
    # ======================================

    def evaluate_predictions(
        df, prediction_column, model_name
    ):

        error = (
            F.col("label") -
            F.col(prediction_column)
        )

        metrics = df.agg(

            F.avg(
                F.abs(error)
            ).alias("MAE"),

            F.sqrt(
                F.avg(F.pow(error, 2))
            ).alias("RMSE"),

            F.sum(
                F.abs(error)
            ).alias("total_absolute_error"),

            F.sum("label").alias("total_actual")

        ).first().asDict()

        total_actual = metrics["total_actual"]

        wape = (
            100 * metrics["total_absolute_error"]
            / total_actual
            if total_actual > 0 else None
        )

        print(f"\n--- {model_name} ---")
        print("MAE:", round(metrics["MAE"], 4))
        print("RMSE:", round(metrics["RMSE"], 4))

        print(
            "WAPE (%):",
            round(wape, 2) if wape is not None
            else "Undefined"
        )

        return {
            "MAE": metrics["MAE"],
            "RMSE": metrics["RMSE"],
            "WAPE": wape
        }


    # ======================================
    # STAGE 7: Seasonal naive baseline
    # ======================================

    baseline_validation = validation.withColumn(
        "baseline_prediction",
        F.col("lag_28").cast("double")
    )

    baseline_validation_metrics = (
        evaluate_predictions(
            baseline_validation,
            "baseline_prediction",
            "BASELINE - VALIDATION"
        )
    )


    # ======================================
    # STAGE 8: Encode categorical features
    # ======================================

    department_encoder = StringIndexer(
        inputCol="dept_id",
        outputCol="department_index",
        handleInvalid="keep"
    )


    # ======================================
    # STAGE 9: Assemble feature vector
    # ======================================

    feature_columns = (
        numeric_features +
        ["department_index"]
    )

    assembler = VectorAssembler(
        inputCols=feature_columns,
        outputCol="features",
        handleInvalid="error"
    )


    # ======================================
    # STAGE 10: Configure ML model
    # ======================================

    gbt = GBTRegressor(
        featuresCol="features",
        labelCol="label",
        predictionCol="prediction",
        maxIter=20,
        maxDepth=5,
        stepSize=0.1,
        seed=42
    )


    # ======================================
    # STAGE 11: Create ML pipeline
    # ======================================

    pipeline = Pipeline(
        stages=[
            department_encoder,
            assembler,
            gbt
        ]
    )


    # ======================================
    # STAGE 12: Train model
    # ======================================

    print("\n--- MODEL TRAINING STARTED ---")

    model = pipeline.fit(train)

    print("Model training completed!")


    # ======================================
    # STAGE 13: Validation predictions
    # ======================================

    validation_predictions = model.transform(
        validation
    ).withColumn(
        "forecast",
        F.greatest(
            F.col("prediction"),
            F.lit(0.0)
        )
    )

    gbt_validation_metrics = evaluate_predictions(
        validation_predictions,
        "forecast",
        "GBT - VALIDATION"
    )


    # ======================================
    # STAGE 14: Refit on training + validation
    # ======================================

    print("\n--- FINAL MODEL REFIT ---")

    final_training = train.unionByName(validation)

    final_model = pipeline.fit(final_training)


    # ======================================
    # STAGE 15: Evaluate unseen test period
    # ======================================

    baseline_test = test.withColumn(
        "baseline_prediction",
        F.col("lag_28").cast("double")
    )

    baseline_test_metrics = evaluate_predictions(
        baseline_test,
        "baseline_prediction",
        "BASELINE - TESTING"
    )

    test_predictions = final_model.transform(
        test
    ).withColumn(
        "forecast",
        F.greatest(
            F.col("prediction"),
            F.lit(0.0)
        )
    )

    gbt_test_metrics = evaluate_predictions(
        test_predictions,
        "forecast",
        "GBT - TESTING"
    )


    # ======================================
    # STAGE 16: Compare model performance
    # ======================================

    baseline_mae = baseline_test_metrics["MAE"]
    model_mae = gbt_test_metrics["MAE"]

    print("\n--- MODEL COMPARISON ---")

    if baseline_mae > 0:

        improvement = (
            (baseline_mae - model_mae)
            / baseline_mae
        ) * 100

        print(
            "MAE improvement over baseline (%):",
            round(improvement, 2)
        )


    # ======================================
    # STAGE 17: Inspect actual predictions
    # ======================================

    print("\n--- SAMPLE PREDICTIONS ---")

    test_predictions.filter(
        F.col("item_id") == "HOBBIES_1_001"
    ).select(
        "item_id",
        "store_id",
        "date",
        "lag_28",
        F.col("label").alias("actual_sales"),
        F.round("forecast", 2).alias(
            "predicted_sales"
        )
    ).orderBy("date").show(
        28,
        truncate=False
    )


    # ======================================
    # STAGE 18: Feature importance
    # ======================================

    print("\n--- FEATURE IMPORTANCE ---")

    importances = (
        final_model.stages[-1].featureImportances
    )

    importance_pairs = sorted(
        zip(feature_columns, importances),
        key=lambda x: x[1],
        reverse=True
    )

    for name, value in importance_pairs:
        print(name, ":", round(float(value), 4))


    # ======================================
    # STAGE 19: Save trained pipeline
    # ======================================

    MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    final_model.write().save(str(MODEL_PATH))

    print("\nModel saved to:", MODEL_PATH)

    print("Machine learning pipeline completed!")

    train.unpersist()
    validation.unpersist()
    test.unpersist()


finally:
    spark.stop()
