
import os
import pendulum

from airflow.sdk import DAG
from airflow.providers.standard.operators.bash import BashOperator


# ==========================================
# 1. Project Configuration
# ==========================================

ROOT = os.environ.get(
    "DEMANDIQ_ROOT",
    os.path.expanduser("~/Documents/DemandIQ")
)

ENV = {
    "PROJECT_ROOT": ROOT,
    "RUN_KEY": "{{ run_id }}"
}


# ==========================================
# 2. Common Execution Configuration
# ==========================================

PREFIX = """
set -euo pipefail

RUN_HASH=$(printf '%s' "$RUN_KEY" | shasum -a 256 | cut -c1-20)

WORK="$PROJECT_ROOT/pipeline_runs/$RUN_HASH"

PYTHON="$PROJECT_ROOT/.venv-spark/bin/python"

export PYSPARK_PYTHON="$PYTHON"

echo "Pipeline workspace: $WORK"
"""


# ==========================================
# 3. Define Airflow DAG
# ==========================================

with DAG(
    dag_id="demandiq_forecasting_pipeline",

    description=(
        "Retail demand forecasting, uncertainty "
        "estimation and inventory risk analysis"
    ),

    start_date=pendulum.datetime(
        2026, 12, 11, tz="UTC"
    ),

    schedule=None,

    catchup=False,

    max_active_runs=1,

    max_active_tasks=1,

    default_args={
        "owner": "tarun",
        "retries": 0
    },

    tags=[
        "DemandIQ",
        "Forecasting",
        "MLOps"
    ]

) as dag:

    # Common BashOperator configuration

    def create_task(task_id, command):

        return BashOperator(
            task_id=task_id,
            bash_command=PREFIX + command,
            env=ENV,
            append_env=True,
            do_xcom_push=False,
            skip_on_exit_code=None
        )


    # ======================================
    # TASK 1: Prepare Workspace
    # ======================================

    prepare_workspace = create_task(
        "prepare_workspace",
        """
        test -d "$PROJECT_ROOT/data/silver"

        test -f "$PROJECT_ROOT/data/raw/calendar.csv"

        test -f "$PROJECT_ROOT/data/scenarios/demo_inventory.csv"

        test -x "$PYTHON"

        mkdir -p "$PROJECT_ROOT/pipeline_runs"

        mkdir "$WORK"

        mkdir "$WORK/scripts"

        mkdir "$WORK/artifacts"

        ln -s "$PROJECT_ROOT/data" "$WORK/data"

        cp "$PROJECT_ROOT/scripts/generate_forecasts.py" "$WORK/scripts/"

        cp "$PROJECT_ROOT/scripts/forecast_uncertainty.py" "$WORK/scripts/"

        cp "$PROJECT_ROOT/scripts/inventory_risk.py" "$WORK/scripts/"

        echo "Workspace prepared successfully"
        """
    )


    # ======================================
    # TASK 2: Generate Demand Forecasts
    # ======================================

    generate_forecasts = create_task(
        "generate_forecasts",
        """
        cd "$WORK"

        "$PYTHON" scripts/generate_forecasts.py
        """
    )


    # ======================================
    # TASK 3: Forecast Uncertainty
    # ======================================

    forecast_uncertainty = create_task(
        "forecast_uncertainty",
        """
        cd "$WORK"

        "$PYTHON" scripts/forecast_uncertainty.py
        """
    )


    # ======================================
    # TASK 4: Inventory Risk - P90
    # ======================================

    inventory_risk_p90 = create_task(
        "inventory_risk_p90",
        """
        cd "$WORK"

        "$PYTHON" scripts/inventory_risk.py \
            --inventory data/scenarios/demo_inventory.csv \
            --service-level 90
        """
    )


    # ======================================
    # TASK 5: Inventory Risk - P95
    # ======================================

    inventory_risk_p95 = create_task(
        "inventory_risk_p95",
        """
        cd "$WORK"

        "$PYTHON" scripts/inventory_risk.py \
            --inventory data/scenarios/demo_inventory.csv \
            --service-level 95
        """
    )


    # ======================================
    # TASK 6: Validate Generated Outputs
    # ======================================

    validate_outputs = create_task(
        "validate_outputs",
        """
        cd "$WORK"

        "$PYTHON" - <<'PYTHON_CODE'

from pathlib import Path
import pandas as pd

root = Path.cwd() / "artifacts"

required = [
    "final_forecast/test_metrics.csv",
    "final_forecast/future_predictions",
    "final_forecast/store_forecast_summary.csv",
    "forecast_uncertainty/probabilistic_forecasts.parquet",
    "forecast_uncertainty/quantile_coverage.csv",
    "forecast_uncertainty/residual_pool.parquet",
    "inventory_risk/inventory_recommendations_p90.csv",
    "inventory_risk/inventory_recommendations_p95.csv"
]

for name in required:

    path = root / name

    if not path.exists():
        raise FileNotFoundError(path)

    print("Validated:", name)


# Validate probabilistic forecasts

forecasts = pd.read_parquet(
    root /
    "forecast_uncertainty/probabilistic_forecasts.parquet"
)

if len(forecasts) != 30490:

    raise ValueError(
        "Incorrect number of forecast series"
    )

if forecasts.duplicated(
    ["item_id", "store_id"]
).any():

    raise ValueError(
        "Duplicate forecast series"
    )

if forecasts[
    ["point_forecast", "P50", "P90", "P95"]
].isna().any().any():

    raise ValueError(
        "Missing forecast values"
    )

if (
    (forecasts["P50"] > forecasts["P90"]).any()
    or
    (forecasts["P90"] > forecasts["P95"]).any()
):

    raise ValueError(
        "Invalid forecast percentiles"
    )

print(
    "Validated product-store combinations:",
    len(forecasts)
)


# Validate inventory recommendations

inventory = pd.read_csv(
    "data/scenarios/demo_inventory.csv"
)

for level in [90, 95]:

    result = pd.read_csv(
        root /
        "inventory_risk" /
        f"inventory_recommendations_p{level}.csv"
    )

    if len(result) != len(inventory):

        raise ValueError(
            "Incorrect inventory scenario count"
        )

    risk = result["stockout_risk_after_order_pct"]

    if not risk.between(
        0, 100 - level + 1e-8
    ).all():

        raise ValueError(
            "Empirical service target not met"
        )

    print(
        f"P{level} inventory recommendations:",
        len(result)
    )

    print(
        f"P{level} recommended order units:",
        result["recommended_order_units"].sum()
    )

print("All pipeline validations passed!")

print("DemandIQ pipeline completed successfully!")

PYTHON_CODE
        """
    )


    # ======================================
    # 4. Define Task Dependencies
    # ======================================

    prepare_workspace >> generate_forecasts

    generate_forecasts >> forecast_uncertainty

    forecast_uncertainty >> [
        inventory_risk_p90,
        inventory_risk_p95
    ]

    [
        inventory_risk_p90,
        inventory_risk_p95
    ] >> validate_outputs
