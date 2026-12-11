
from pathlib import Path
import csv
import math
import mlflow


# ==========================================
# STAGE 1: Configuration
# ==========================================

ROOT = Path(__file__).resolve().parents[1]

ARTIFACTS = ROOT / "artifacts"

TRACKING_URI = "http://127.0.0.1:5000"

mlflow.set_tracking_uri(TRACKING_URI)

RUN_COUNT = 0


# ==========================================
# STAGE 2: Read saved experiment results
# ==========================================

def read_csv(path):

    if not path.is_file():
        raise FileNotFoundError(
            f"Missing experiment artifact: {path}"
        )

    with path.open(newline="") as file:

        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(
            f"Empty experiment artifact: {path}"
        )

    return rows


def numeric(value):

    try:
        result = float(value)

        if math.isfinite(result):
            return result

    except (ValueError, TypeError):
        pass

    return None


# ==========================================
# STAGE 3: Common MLflow logging function
# ==========================================

def log_run(
    experiment,
    run_name,
    parameters,
    metrics,
    artifact_files,
    tags=None
):

    global RUN_COUNT

    mlflow.set_experiment(experiment)

    with mlflow.start_run(
        run_name=run_name
    ) as run:

        mlflow.set_tags({
            "project": "DemandIQ",
            "dataset": "Walmart_M5",
            "run_type": "historical_result_import",
            **(tags or {})
        })

        mlflow.log_params(parameters)

        valid_metrics = {
            name: float(value)
            for name, value in metrics.items()
            if numeric(value) is not None
        }

        mlflow.log_metrics(valid_metrics)

        for artifact in artifact_files:

            if artifact.is_file():
                mlflow.log_artifact(
                    str(artifact)
                )

        RUN_COUNT += 1

        print(
            f"Logged: {run_name} | "
            f"Run ID: {run.info.run_id}"
        )


# ==========================================
# STAGE 4: Pilot model comparison
# ==========================================

pilot_path = (
    ARTIFACTS /
    "boosting_pilot" /
    "validation_metrics.csv"
)

pilot_rows = read_csv(pilot_path)

print("\n--- PILOT MODEL EXPERIMENTS ---")

for row in pilot_rows:

    model = row["model"]

    log_run(
        experiment="DemandIQ_Pilot_Comparison",
        run_name=model,

        parameters={
            "model": model,
            "store": "CA_1",
            "forecast_horizon": 28,
            "training_days": 180,
            "validation_days": 28
        },

        metrics={
            "validation_MAE": row["MAE"],
            "validation_RMSE": row["RMSE"],
            "validation_WAPE": row["WAPE"]
        },

        artifact_files=[pilot_path]
    )


# ==========================================
# STAGE 5: Hyperparameter tuning
# ==========================================

tuning_dir = (
    ARTIFACTS / "model_tuning"
)

tuning_path = (
    tuning_dir / "backtest_summary.csv"
)

tuning_rows = read_csv(tuning_path)

print("\n--- HYPERPARAMETER TUNING ---")

for row in tuning_rows:

    model = row["model"]

    log_run(
        experiment="DemandIQ_Hyperparameter_Tuning",
        run_name=model,

        parameters={
            "model": model,
            "store": "CA_1",
            "backtest_folds": 3,
            "forecast_horizon": 28
        },

        metrics={
            "backtest_MAE": row["MAE"],
            "backtest_RMSE": row["RMSE"],
            "backtest_WAPE": row["WAPE"],
            "MAE_std": row["MAE_std"],
            "evaluated_records": row["records"]
        },

        artifact_files=[
            tuning_path,
            tuning_dir / "fold_metrics.csv",
            tuning_dir / "experiment_metadata.json"
        ]
    )


# ==========================================
# STAGE 6: Multi-store backtesting
# ==========================================

multistore_dir = (
    ARTIFACTS / "multistore_backtest"
)

multistore_path = (
    multistore_dir / "overall_metrics.csv"
)

multistore_rows = read_csv(multistore_path)

winner = min(
    multistore_rows,
    key=lambda row: float(row["MAE"])
)["model"]

print("\n--- MULTI-STORE BACKTESTING ---")

for row in multistore_rows:

    model = row["model"]

    log_run(
        experiment="DemandIQ_MultiStore_Backtesting",
        run_name=model,

        parameters={
            "model": model,
            "stores": 10,
            "product_store_series": 30490,
            "backtest_folds": 3,
            "forecast_horizon": 28
        },

        metrics={
            "backtest_MAE": row["MAE"],
            "backtest_RMSE": row["RMSE"],
            "backtest_WAPE": row["WAPE"],
            "evaluated_records": row["records"]
        },

        artifact_files=[
            multistore_path,
            multistore_dir / "store_model_summary.csv",
            multistore_dir / "best_model_per_store.csv"
        ],

        tags={
            "model_role": (
                "champion"
                if model == winner
                else "challenger"
            )
        }
    )


# ==========================================
# STAGE 7: Final historical evaluation
# ==========================================

forecast_dir = (
    ARTIFACTS / "final_forecast"
)

test_path = (
    forecast_dir / "test_metrics.csv"
)

test_rows = read_csv(test_path)

print("\n--- FINAL FORECAST EVALUATION ---")

for row in test_rows:

    log_run(
        experiment="DemandIQ_Final_Evaluation",
        run_name=row["model"],

        parameters={
            "model": row["model"],
            "forecast_origin": 1913,
            "forecast_horizon": 28,
            "stores": 10
        },

        metrics={
            "test_MAE": row["MAE"],
            "test_RMSE": row["RMSE"],
            "test_WAPE": row["WAPE"],
            "test_BIAS": row["BIAS"],
            "evaluated_records": row["records"]
        },

        artifact_files=[
            test_path,
            forecast_dir / "store_test_metrics.csv",
            forecast_dir / "store_forecast_summary.csv"
        ],

        tags={
            "evaluation_type": "retrospective"
        }
    )


# ==========================================
# STAGE 8: Uncertainty calibration
# ==========================================

uncertainty_dir = (
    ARTIFACTS / "forecast_uncertainty"
)

coverage_path = (
    uncertainty_dir / "quantile_coverage.csv"
)

coverage_rows = read_csv(coverage_path)

coverage_metrics = {}

for row in coverage_rows:

    quantile = row["quantile"]

    observed = float(
        row["observed_coverage_pct"]
    )

    nominal = float(
        row["nominal_coverage_pct"]
    )

    coverage_metrics[
        f"{quantile}_observed_coverage"
    ] = observed

    coverage_metrics[
        f"{quantile}_coverage_gap"
    ] = observed - nominal

print("\n--- UNCERTAINTY CALIBRATION ---")

log_run(
    experiment="DemandIQ_Uncertainty_Calibration",
    run_name="Empirical_Residual_Bootstrap",

    parameters={
        "forecast_horizon": 28,
        "historical_residuals": 24,
        "simulations_per_series": 2000,
        "product_store_series": 30490,
        "random_seed": 42
    },

    metrics={
        **coverage_metrics,
        "future_simulations": 30490 * 2000,
        "historical_simulations": 30490 * 2000
    },

    artifact_files=[
        coverage_path
    ],

    tags={
        "method": "Monte_Carlo",
        "coverage_status": "upper_quantile_undercoverage"
    }
)


# ==========================================
# STAGE 9: Inventory risk analysis
# ==========================================

inventory_dir = (
    ARTIFACTS / "inventory_risk"
)

print("\n--- INVENTORY RISK EXPERIMENTS ---")

for service_level in [90, 95]:

    inventory_path = (
        inventory_dir /
        f"inventory_recommendations_p{service_level}.csv"
    )

    rows = read_csv(inventory_path)

    shortage_before = sum(
        float(row["expected_shortage_units"])
        for row in rows
    )

    shortage_after = sum(
        float(row["expected_shortage_after_order"])
        for row in rows
    )

    shortage_reduction = (
        100 * (
            shortage_before - shortage_after
        ) / shortage_before
        if shortage_before > 0
        else 0
    )

    metrics = {
        "total_available_inventory": sum(
            float(row["available_units"])
            for row in rows
        ),

        "recommended_order_units": sum(
            float(row["recommended_order_units"])
            for row in rows
        ),

        "expected_shortage_before": shortage_before,

        "expected_shortage_after": shortage_after,

        "expected_shortage_reduction_pct":
            shortage_reduction,

        "max_stockout_risk_after_pct": max(
            float(row["stockout_risk_after_order_pct"])
            for row in rows
        ),

        "products_requiring_replenishment": sum(
            row["decision"] == "REPLENISH"
            for row in rows
        )
    }

    log_run(
        experiment="DemandIQ_Inventory_Risk",
        run_name=f"P{service_level}_Policy",

        parameters={
            "service_level_target": service_level,
            "inventory_combinations": len(rows),
            "forecast_horizon": 28,
            "historical_residuals": 24
        },

        metrics=metrics,

        artifact_files=[inventory_path],

        tags={
            "inventory_source": "hypothetical_demo",
            "risk_method": "empirical_distribution"
        }
    )


# ==========================================
# STAGE 10: Summary
# ==========================================

print("\n--- MLFLOW TRACKING SUMMARY ---")

print("Runs logged:", RUN_COUNT)

print("Selected forecasting approach:", winner)

print("Tracking server:", TRACKING_URI)

print(
    "Experiment tracking completed successfully!"
)
