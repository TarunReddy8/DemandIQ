
import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline

from xgboost import XGBRegressor


# ==========================================
# STAGE 1: Configuration
# ==========================================

ALL_STORES = [
    "CA_1", "CA_2", "CA_3", "CA_4",
    "TX_1", "TX_2", "TX_3",
    "WI_1", "WI_2", "WI_3"
]

parser = argparse.ArgumentParser()

parser.add_argument(
    "--store",
    choices=ALL_STORES,
    default=None
)

args = parser.parse_args()

STORES = [args.store] if args.store else ALL_STORES

ROOT = Path(__file__).resolve().parents[1]

INPUT_PATH = ROOT / "data" / "silver"

OUTPUT_PATH = ROOT / "artifacts" / (
    f"multistore_backtest_{args.store}"
    if args.store
    else "multistore_backtest"
)

OUTPUT_PATH.mkdir(
    parents=True,
    exist_ok=True
)

TRAIN_START = 1706
VALIDATION_END = 1913
HISTORY_START = TRAIN_START - 56

FOLDS = [
    (1, 1829, 1830, 1857),
    (2, 1857, 1858, 1885),
    (3, 1885, 1886, 1913)
]


# ==========================================
# STAGE 2: Initialize Spark
# ==========================================

spark = (
    SparkSession.builder
    .appName("DemandIQ-MultiStore")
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


# ==========================================
# STAGE 3: Define features
# ==========================================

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
    "snap_active"
]

categorical_features = ["dept_id"]

feature_columns = (
    numeric_features +
    categorical_features
)


# ==========================================
# STAGE 4: Prepare one store's data
# ==========================================

def prepare_store_data(store):

    df = (
        spark.read.parquet(str(INPUT_PATH))
        .filter(F.col("store_id") == store)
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

    w = Window.partitionBy(
        "item_id", "store_id"
    ).orderBy("date")

    w7 = w.rowsBetween(-34, -28)
    w28 = w.rowsBetween(-55, -28)

    # Historical lag features

    for lag_days in [28, 35, 42, 56]:

        df = df.withColumn(
            f"lag_{lag_days}",
            F.lag(
                "units_sold", lag_days
            ).over(w)
        )

    # Rolling statistical features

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

    # Pricing features

    df = df.withColumn(
        "price_lag_28",
        F.lag("sell_price", 28).over(w)
    ).withColumn(
        "available_lag_28",
        F.lag("is_available", 28).over(w)
    ).fillna({
        "price_lag_28": 0.0
    })

    # Calendar features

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

    # Select correct SNAP feature by state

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

    df = df.filter(
        F.col("day_index") >= TRAIN_START
    ).select(
        "item_id",
        "day_index",
        "units_sold",
        *feature_columns
    )

    pdf = df.toPandas()

    # Data validation

    expected_rows = 3049 * (
        VALIDATION_END - TRAIN_START + 1
    )

    if len(pdf) != expected_rows:
        raise ValueError(
            f"Unexpected row count for {store}"
        )

    if pdf[feature_columns + ["units_sold"]].isna().any().any():
        raise ValueError(
            f"Missing model features for {store}"
        )

    if pdf.duplicated(
        ["item_id", "day_index"]
    ).any():
        raise ValueError(
            f"Duplicate records for {store}"
        )

    if pdf["item_id"].nunique() != 3049:
        raise ValueError(
            f"Unexpected product count for {store}"
        )

    return pdf


# ==========================================
# STAGE 5: Create XGBoost pipelines
# ==========================================

def build_model(model_name):

    configs = {
        "XGB_Default": {
            "n_estimators": 200,
            "max_depth": 6,
            "learning_rate": 0.05,
            "reg_alpha": 0,
            "reg_lambda": 1
        },

        "XGB_Deep": {
            "n_estimators": 300,
            "max_depth": 8,
            "learning_rate": 0.03,
            "reg_alpha": 0.5,
            "reg_lambda": 3
        }
    }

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

    model = XGBRegressor(
        **configs[model_name],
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


# ==========================================
# STAGE 6: Evaluation function
# ==========================================

results = []


def evaluate(
    store,
    model,
    fold,
    actual,
    predicted
):

    actual = np.asarray(
        actual, dtype=np.float64
    )

    predicted = np.maximum(
        np.asarray(
            predicted, dtype=np.float64
        ),
        0
    )

    if not np.isfinite(predicted).all():
        raise ValueError("Invalid predictions")

    errors = actual - predicted

    abs_error = np.abs(errors).sum()
    sq_error = np.square(errors).sum()

    mae = abs_error / len(actual)

    rmse = np.sqrt(
        sq_error / len(actual)
    )

    wape = (
        100 * abs_error / actual.sum()
        if actual.sum() > 0
        else np.nan
    )

    results.append({
        "store": store,
        "model": model,
        "fold": fold,
        "records": len(actual),
        "absolute_error": abs_error,
        "squared_error": sq_error,
        "actual_total": actual.sum(),
        "MAE": mae,
        "RMSE": rmse,
        "WAPE": wape
    })

    print(
        f"{store} | {model} | "
        f"Fold {fold} | "
        f"MAE: {mae:.4f} | "
        f"RMSE: {rmse:.4f} | "
        f"WAPE: {wape:.2f}%"
    )


# ==========================================
# STAGE 7: Process stores sequentially
# ==========================================

try:

    for store in STORES:

        print("\n" + "=" * 60)
        print("PROCESSING STORE:", store)
        print("=" * 60)

        pdf = prepare_store_data(store)

        print("Prepared records:", len(pdf))

        for fold, train_end, val_start, val_end in FOLDS:

            print(f"\n--- FOLD {fold} ---")

            train = pdf[
                pdf["day_index"].between(
                    TRAIN_START, train_end
                )
            ]

            validation = pdf[
                pdf["day_index"].between(
                    val_start, val_end
                )
            ]

            if len(validation) != 85372:
                raise ValueError(
                    "Unexpected validation size"
                )

            X_train = train[feature_columns]
            y_train = train["units_sold"]

            X_val = validation[feature_columns]
            y_val = validation["units_sold"]

            # Model 1: Seasonal naive

            evaluate(
                store,
                "Seasonal_Naive",
                fold,
                y_val,
                validation["lag_28"]
            )

            # Model 2: Horizon-safe rolling mean

            evaluate(
                store,
                "Rolling_Mean",
                fold,
                y_val,
                validation["mean_28"]
            )

            # Model 3: Fixed-origin rolling mean
            # Use the latest 28 known days at
            # the beginning of the forecast.

            recent_history = train[
                train["day_index"].between(
                    train_end - 27,
                    train_end
                )
            ]

            product_means = (
                recent_history
                .groupby("item_id")["units_sold"]
                .mean()
            )

            fixed_predictions = (
                validation["item_id"]
                .map(product_means)
            )

            evaluate(
                store,
                "Fixed_Origin_Mean",
                fold,
                y_val,
                fixed_predictions
            )

            # Models 4 and 5: XGBoost

            for model_name in [
                "XGB_Default",
                "XGB_Deep"
            ]:

                print(f"Training {model_name}...")

                pipeline = build_model(
                    model_name
                )

                pipeline.fit(
                    X_train,
                    y_train
                )

                predictions = pipeline.predict(
                    X_val
                )

                evaluate(
                    store,
                    model_name,
                    fold,
                    y_val,
                    predictions
                )

                del pipeline, predictions

                gc.collect()

            del train, validation
            del X_train, X_val, y_train, y_val
            del recent_history, product_means
            del fixed_predictions

        # Save progress after every store

        pd.DataFrame(results).to_csv(
            OUTPUT_PATH / "fold_metrics.csv",
            index=False
        )

        del pdf

        gc.collect()

        print(f"\nStore {store} completed.")


finally:

    spark.stop()


# ==========================================
# STAGE 8: Aggregate evaluation metrics
# ==========================================

fold_results = pd.DataFrame(results)


def summarize(group_columns):

    summary = fold_results.groupby(
        group_columns
    ).agg(
        records=("records", "sum"),
        absolute_error=("absolute_error", "sum"),
        squared_error=("squared_error", "sum"),
        actual_total=("actual_total", "sum")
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
        / summary["actual_total"].replace(
            0, np.nan
        )
    )

    return summary[
        group_columns +
        ["records", "MAE", "RMSE", "WAPE"]
    ]


# ==========================================
# STAGE 9: Store-level model comparison
# ==========================================

store_summary = summarize([
    "store", "model"
])

store_summary = store_summary.sort_values(
    ["store", "MAE"]
)

store_summary.to_csv(
    OUTPUT_PATH / "store_model_summary.csv",
    index=False
)

best_per_store = (
    store_summary
    .sort_values(["store", "MAE"])
    .groupby("store", as_index=False)
    .head(1)
)

print("\n--- BEST MODEL PER STORE ---")

print(
    best_per_store
    .round(4)
    .to_string(index=False)
)

best_per_store.to_csv(
    OUTPUT_PATH / "best_model_per_store.csv",
    index=False
)


# ==========================================
# STAGE 10: Overall model comparison
# ==========================================

overall = summarize(["model"])

overall = overall.sort_values("MAE")

print("\n--- OVERALL MODEL COMPARISON ---")

print(
    overall.round(4).to_string(index=False)
)

overall.to_csv(
    OUTPUT_PATH / "overall_metrics.csv",
    index=False
)

print("\nBest overall approach:")
print(overall.iloc[0]["model"])

print("\nResults saved to:", OUTPUT_PATH)

print("Multi-store backtesting completed!")
