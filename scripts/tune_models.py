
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



# STAGE 10: Validate prepared data

import json

OUTPUT_PATH = ROOT / "artifacts" / "model_tuning"

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

required_columns = feature_columns + ["units_sold"]

if pdf[required_columns].isna().any().any():
    raise ValueError("Missing model features")

if pdf.duplicated(
    ["item_id", "day_index"]
).any():
    raise ValueError("Duplicate product-day records")


# STAGE 11: Define backtesting folds

folds = [
    {
        "fold": 1,
        "train_end": 1829,
        "val_start": 1830,
        "val_end": 1857
    },
    {
        "fold": 2,
        "train_end": 1857,
        "val_start": 1858,
        "val_end": 1885
    },
    {
        "fold": 3,
        "train_end": 1885,
        "val_start": 1886,
        "val_end": 1913
    }
]


# STAGE 12: Define candidate configurations

xgb_configs = {

    "XGB_Default": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.05,
        "reg_alpha": 0,
        "reg_lambda": 1
    },

    "XGB_Shallow": {
        "n_estimators": 300,
        "max_depth": 4,
        "learning_rate": 0.03,
        "reg_alpha": 0.1,
        "reg_lambda": 2
    },

    "XGB_Deep": {
        "n_estimators": 300,
        "max_depth": 8,
        "learning_rate": 0.03,
        "reg_alpha": 0.5,
        "reg_lambda": 3
    }
}


# STAGE 13: Build preprocessing and ML pipeline

def build_pipeline(name):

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

    if name == "LightGBM":

        model = LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            num_leaves=31,
            max_depth=6,
            n_jobs=2,
            random_state=42,
            verbosity=-1
        )

    else:

        model = XGBRegressor(
            **xgb_configs[name],
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            tree_method="hist",
            n_jobs=2,
            random_state=42
        )

    return Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])


# STAGE 14: Evaluation function

results = []


def evaluate(name, fold, actual, predicted):

    actual = np.asarray(
        actual, dtype=np.float64
    )

    predicted = np.maximum(
        np.asarray(predicted, dtype=np.float64),
        0
    )

    errors = actual - predicted

    absolute_error = np.abs(errors).sum()
    squared_error = np.square(errors).sum()

    mae = absolute_error / len(actual)

    rmse = np.sqrt(
        squared_error / len(actual)
    )

    wape = (
        100 * absolute_error / actual.sum()
        if actual.sum() > 0
        else np.nan
    )

    results.append({
        "model": name,
        "fold": fold,
        "records": len(actual),
        "absolute_error": absolute_error,
        "squared_error": squared_error,
        "actual_total": actual.sum(),
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    })

    print(
        f"{name} | Fold {fold} | "
        f"MAE: {mae:.4f} | "
        f"RMSE: {rmse:.4f} | "
        f"WAPE: {wape:.2f}%"
    )


# STAGE 15: Run time-series backtesting

model_names = [
    "XGB_Default",
    "XGB_Shallow",
    "XGB_Deep",
    "LightGBM"
]

for fold in folds:

    fold_id = fold["fold"]

    print(f"\n--- BACKTEST FOLD {fold_id} ---")

    train = pdf[
        pdf["day_index"].between(
            TRAIN_START,
            fold["train_end"]
        )
    ]

    validation = pdf[
        pdf["day_index"].between(
            fold["val_start"],
            fold["val_end"]
        )
    ]

    expected_train_rows = 3049 * (
        fold["train_end"] - TRAIN_START + 1
    )

    if len(train) != expected_train_rows:
        raise ValueError(
            "Unexpected training row count"
        )

    if len(validation) != 85372:
        raise ValueError(
            "Unexpected validation row count"
        )

    print("Training records:", len(train))
    print("Validation records:", len(validation))

    X_train = train[feature_columns]
    y_train = train["units_sold"]

    X_val = validation[feature_columns]
    y_val = validation["units_sold"]

    # Baseline 1
    evaluate(
        "Seasonal_Naive",
        fold_id,
        y_val,
        validation["lag_28"]
    )

    # Baseline 2
    evaluate(
        "Rolling_Mean",
        fold_id,
        y_val,
        validation["mean_28"]
    )

    # Machine learning models
    for name in model_names:

        print(f"\nTraining {name}...")

        pipeline = build_pipeline(name)

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_val)

        evaluate(
            name,
            fold_id,
            y_val,
            predictions
        )

        del pipeline


# STAGE 16: Aggregate backtesting results

fold_results = pd.DataFrame(results)

fold_results.to_csv(
    OUTPUT_PATH / "fold_metrics.csv",
    index=False
)

summary = fold_results.groupby("model").agg(
    records=("records", "sum"),
    absolute_error=("absolute_error", "sum"),
    squared_error=("squared_error", "sum"),
    actual_total=("actual_total", "sum"),
    MAE_std=("MAE", "std")
).reset_index()

summary["MAE"] = (
    summary["absolute_error"]
    / summary["records"]
)

summary["RMSE"] = np.sqrt(
    summary["squared_error"]
    / summary["records"]
)

summary["WAPE"] = (
    100 * summary["absolute_error"]
    / summary["actual_total"].replace(0, np.nan)
)

summary = summary.sort_values("MAE")

comparison = summary[
    [
        "model",
        "records",
        "MAE",
        "RMSE",
        "WAPE",
        "MAE_std"
    ]
]

print("\n--- FINAL BACKTESTING RESULTS ---")

print(
    comparison.round(4).to_string(index=False)
)

comparison.to_csv(
    OUTPUT_PATH / "backtest_summary.csv",
    index=False
)


# STAGE 17: Select best-performing approach

best_model_name = summary.iloc[0]["model"]

print("\nBest forecasting approach:")
print(best_model_name)

print(
    "Backtesting MAE:",
    round(summary.iloc[0]["MAE"], 4)
)


# STAGE 18: Refit selected model

final_train = pdf[
    pdf["day_index"].between(
        TRAIN_START,
        VALIDATION_END
    )
]

if best_model_name in model_names:

    print("\nRefitting best ML model...")

    best_pipeline = build_pipeline(
        best_model_name
    )

    best_pipeline.fit(
        final_train[feature_columns],
        final_train["units_sold"]
    )

    joblib.dump(
        best_pipeline,
        OUTPUT_PATH / "best_model.joblib"
    )

    print("Best ML model saved.")

else:

    print(
        "Statistical baseline performed best."
    )

    print(
        "No trained ML model required "
        "for this forecasting approach."
    )


# STAGE 19: Save experiment metadata

metadata = {
    "best_model": best_model_name,
    "selection_metric": "backtest_MAE",
    "backtest_mae": float(
        summary.iloc[0]["MAE"]
    ),
    "training_records": len(final_train),
    "training_start_day": TRAIN_START,
    "training_end_day": VALIDATION_END,
    "forecast_horizon": 28,
    "features": feature_columns,
    "hyperparameters": xgb_configs.get(
        best_model_name, {}
    )
}

with open(
    OUTPUT_PATH / "experiment_metadata.json",
    "w"
) as file:

    json.dump(
        metadata,
        file,
        indent=4
    )

print("\nArtifacts saved to:", OUTPUT_PATH)

print(
    "Hyperparameter tuning and "
    "backtesting completed successfully!"
)

