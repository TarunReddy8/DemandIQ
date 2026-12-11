
from pathlib import Path

import numpy as np
import pandas as pd
import joblib

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


# STAGE 1: Configure paths

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "silver"
OUTPUT_PATH = ROOT / "artifacts" / "boosting_pilot"

TRAIN_START = 1706
TRAIN_END = 1885

VALIDATION_START = 1886
VALIDATION_END = 1913

HISTORY_START = TRAIN_START - 56


# STAGE 2: Initialize Spark

spark = (
    SparkSession.builder
    .appName("DemandIQ-BoostingModels")
    .master("local[2]")
    .config("spark.driver.memory", "2g")
    .config("spark.sql.shuffle.partitions", "16")
    .config(
        "spark.sql.execution.arrow.pyspark.enabled",
        "true"
    )
    .getOrCreate()
)

spark.sparkContext.setLogLevel("WARN")


try:

    # STAGE 3: Load historical records

    df = (
        spark.read.parquet(str(INPUT_PATH))
        .filter(F.col("store_id") == "CA_1")
        .filter(F.col("year") >= 2015)
        .withColumn(
            "day_index",
            F.regexp_extract(
                "d", r"^d_(\d+)$", 1
            ).cast("int")
        )
        .filter(
            F.col("day_index").between(
                HISTORY_START,
                VALIDATION_END
            )
        )
    )


    # STAGE 4: Define historical windows

    w = Window.partitionBy(
        "item_id",
        "store_id"
    ).orderBy("date")

    w7 = w.rowsBetween(-34, -28)

    w28 = w.rowsBetween(-55, -28)


    # STAGE 5: Generate historical lag features

    for lag_days in [28, 35, 42, 56]:

        df = df.withColumn(
            f"lag_{lag_days}",
            F.lag(
                "units_sold", lag_days
            ).over(w)
        )


    # STAGE 6: Rolling statistics

    df = df.withColumn(
        "mean_7",
        F.avg("units_sold").over(w7)
    ).withColumn(
        "mean_28",
        F.avg("units_sold").over(w28)
    ).withColumn(
        "std_28",
        F.stddev_samp("units_sold").over(w28)
    )


    # STAGE 7: Historical pricing features

    df = df.withColumn(
        "price_lag_28",
        F.lag("sell_price", 28).over(w)
    ).withColumn(
        "available_lag_28",
        F.lag("is_available", 28).over(w)
    )

    # Zero is a missing-price sentinel.
    # Availability is preserved separately.

    df = df.fillna({
        "price_lag_28": 0.0
    })


    # STAGE 8: Calendar features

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


    # STAGE 9: Select model features

    numeric_features = [
        "lag_28",
        "lag_35",
        "lag_42",
        "lag_56",
        "mean_7",
        "mean_28",
        "std_28",
        "price_lag_28",
        "available_lag_28",
        "wday",
        "month",
        "day_of_month",
        "week_of_year",
        "is_weekend",
        "is_event",
        "snap_CA"
    ]

    categorical_features = ["dept_id"]

    feature_columns = (
        numeric_features +
        categorical_features
    )

    df = df.filter(
        F.col("day_index") >= TRAIN_START
    ).select(
        "item_id",
        "day_index",
        "units_sold",
        *feature_columns
    )

    print("\n--- PREPARING MODEL DATA ---")

    # Only transfer one store's selected records
    # into local Pandas memory.

    pdf = df.toPandas()

finally:

    spark.stop()


# STAGE 10: Validate and split data

required_columns = (
    feature_columns + ["units_sold"]
)

if pdf[required_columns].isna().any().any():
    raise ValueError("Missing model features detected")

if pdf.duplicated(
    ["item_id", "day_index"]
).any():
    raise ValueError("Duplicate product-day records")

train = pdf[
    pdf["day_index"].between(
        TRAIN_START, TRAIN_END
    )
]

validation = pdf[
    pdf["day_index"].between(
        VALIDATION_START,
        VALIDATION_END
    )
]

if len(train) != 548820:
    raise ValueError("Unexpected training row count")

if len(validation) != 85372:
    raise ValueError("Unexpected validation row count")

X_train = train[feature_columns]
y_train = train["units_sold"]

X_val = validation[feature_columns]
y_val = validation["units_sold"]

print("\n--- DATASET SPLIT ---")
print("Training records:", len(train))
print("Validation records:", len(validation))


# STAGE 11: Evaluation function

results = []


def evaluate(name, actual, predicted):

    actual = np.asarray(actual)
    predicted = np.maximum(
        np.asarray(predicted), 0
    )

    errors = actual - predicted

    mae = np.mean(np.abs(errors))

    rmse = np.sqrt(
        np.mean(errors ** 2)
    )

    wape = (
        100 * np.sum(np.abs(errors))
        / np.sum(actual)
        if np.sum(actual) > 0
        else np.nan
    )

    result = {
        "model": name,
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    }

    results.append(result)

    print(f"\n--- {name} ---")
    print("MAE:", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("WAPE (%):", round(wape, 2))


# STAGE 12: Baseline models

evaluate(
    "Seasonal Naive",
    y_val,
    validation["lag_28"]
)

evaluate(
    "Historical Rolling Mean",
    y_val,
    validation["mean_28"]
)


# STAGE 13: Configure boosting algorithms

models = {

    "XGBoost": XGBRegressor(
        n_estimators=200,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        tree_method="hist",
        n_jobs=2,
        random_state=42
    ),

    "LightGBM": LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=6,
        n_jobs=2,
        random_state=42,
        verbosity=-1
    )
}

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True
)


# STAGE 14: Train and evaluate each model

for name, model in models.items():

    print(f"\nTraining {name}...")

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                "passthrough",
                numeric_features
            ),
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32
                ),
                categorical_features
            )
        ]
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(
        X_train,
        y_train
    )

    predictions = pipeline.predict(X_val)

    evaluate(
        name,
        y_val,
        predictions
    )

    model_path = (
        OUTPUT_PATH /
        f"{name.lower()}.joblib"
    )

    joblib.dump(pipeline, model_path)

    print("Model saved:", model_path)


# STAGE 15: Final model comparison

comparison = pd.DataFrame(results)

comparison = comparison.sort_values("MAE")

print("\n--- FINAL VALIDATION COMPARISON ---")

print(
    comparison.round(4).to_string(index=False)
)

comparison.to_csv(
    OUTPUT_PATH / "validation_metrics.csv",
    index=False
)

print("\nLowest validation MAE:")

print(comparison.iloc[0]["model"])

print("\nModel comparison completed successfully!")
