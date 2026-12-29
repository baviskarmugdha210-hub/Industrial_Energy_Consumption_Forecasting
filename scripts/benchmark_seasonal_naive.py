from pathlib import Path

import pandas as pd

from energy_forecasting.evaluation.backtesting import (
    rolling_origin_backtest,
)
from energy_forecasting.evaluation.metrics import calculate_metrics
from energy_forecasting.models.seasonal_naive import (
    seasonal_naive_forecast,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
INPUT_FILE = PROJECT_ROOT / "data" / "processed" / "meter_readings.csv"
OUTPUT_DIR = PROJECT_ROOT / "reports"

INITIAL_TRAIN_SIZE = 720
FORECAST_HORIZON = 24
STEP_SIZE = 168
SEASONAL_PERIOD = 24


def main():
    """Benchmark seasonal-naive forecasts for every equipment unit."""

    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input dataset not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "timestamp",
        "equipment_id",
        "energy_kwh",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="raise")
    df["energy_kwh"] = pd.to_numeric(df["energy_kwh"], errors="raise")

    if df[list(required_columns)].isna().any().any():
        raise ValueError("Required benchmark columns contain missing values.")

    metrics_results = []
    prediction_results = []

    equipment_groups = df.groupby("equipment_id", sort=True)

    print(f"Dataset records: {len(df):,}")
    print(f"Equipment units: {len(equipment_groups)}")
    print("Starting seasonal-naive benchmark...\n")

    for equipment_id, equipment_df in equipment_groups:
        equipment_df = (
            equipment_df.sort_values("timestamp")
            .reset_index(drop=True)
        )

        if equipment_df["timestamp"].duplicated().any():
            raise ValueError(
                f"Duplicate timestamps found for {equipment_id}."
            )

        time_differences = equipment_df["timestamp"].diff().dropna()

        if not time_differences.eq(pd.Timedelta(hours=1)).all():
            raise ValueError(
                f"{equipment_id} does not have a continuous hourly timeline."
            )

        values = equipment_df["energy_kwh"]

        if len(values) < INITIAL_TRAIN_SIZE + FORECAST_HORIZON:
            raise ValueError(
                f"Insufficient observations for {equipment_id}."
            )

        predictions = rolling_origin_backtest(
            values=values,
            forecast_fn=lambda train, horizon: seasonal_naive_forecast(
                train,
                horizon,
                SEASONAL_PERIOD,
            ),
            initial_train_size=INITIAL_TRAIN_SIZE,
            horizon=FORECAST_HORIZON,
            step=STEP_SIZE,
        )

        metrics = calculate_metrics(
            predictions["actual"],
            predictions["predicted"],
        )

        metrics_results.append({
            "equipment_id": equipment_id,
            "equipment_type": equipment_df["equipment_type"].iloc[0]
            if "equipment_type" in equipment_df.columns
            else "Unknown",
            "observations": len(values),
            "forecast_windows": predictions["origin"].nunique(),
            "forecast_hours": len(predictions),
            **metrics,
        })

        prediction_timestamps = equipment_df["timestamp"].iloc[
            (
                predictions["origin"]
                + predictions["forecast_step"]
                - 1
            ).to_numpy()
        ].reset_index(drop=True)

        predictions.insert(0, "timestamp", prediction_timestamps)
        predictions.insert(0, "equipment_id", equipment_id)

        prediction_results.append(predictions)

        print(
            f"{equipment_id}: "
            f"MAE={metrics['MAE']:.4f}, "
            f"RMSE={metrics['RMSE']:.4f}, "
            f"MAPE={metrics['MAPE']:.2f}%"
        )

    metrics_df = pd.DataFrame(metrics_results)
    predictions_df = pd.concat(prediction_results, ignore_index=True)

    overall_metrics = calculate_metrics(
        predictions_df["actual"],
        predictions_df["predicted"],
    )

    overall_row = {
        "equipment_id": "ALL_EQUIPMENT",
        "equipment_type": "Overall",
        "observations": len(df),
        "forecast_windows": predictions_df[
            ["equipment_id", "origin"]
        ].drop_duplicates().shape[0],
        "forecast_hours": len(predictions_df),
        **overall_metrics,
    }

    metrics_df = pd.concat(
        [metrics_df, pd.DataFrame([overall_row])],
        ignore_index=True,
    )

    predictions_df["absolute_error"] = (
        predictions_df["actual"] - predictions_df["predicted"]
    ).abs()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    metrics_file = OUTPUT_DIR / "seasonal_naive_metrics.csv"
    predictions_file = OUTPUT_DIR / "seasonal_naive_predictions.csv"

    metrics_df.to_csv(metrics_file, index=False)
    predictions_df.to_csv(predictions_file, index=False)

    print("\nOverall benchmark:")
    for metric, value in overall_metrics.items():
        print(f"{metric}: {value:.4f}")

    print(f"\nMetrics saved: {metrics_file}")
    print(f"Predictions saved: {predictions_file}")
    print(f"Total forecast records: {len(predictions_df):,}")


if __name__ == "__main__":
    main()




