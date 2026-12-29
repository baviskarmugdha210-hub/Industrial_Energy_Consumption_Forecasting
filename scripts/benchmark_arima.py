import pandas as pd

from energy_forecasting.evaluation.backtesting import rolling_origin_backtest
from energy_forecasting.evaluation.metrics import calculate_metrics
from energy_forecasting.models.arima_forecaster import arima_forecast

DATA_PATH = "data/processed/meter_readings.csv"
INITIAL_TRAIN_SIZE = 720
HORIZON = 24
STEP = 168


def main():
    df = pd.read_csv(DATA_PATH)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values(["equipment_id", "timestamp"])

    all_predictions = []
    all_metrics = []

    for equipment_id, group in df.groupby("equipment_id"):
        values = group["energy_kwh"].reset_index(drop=True)

        if len(values) < INITIAL_TRAIN_SIZE + HORIZON:
            continue

        predictions = rolling_origin_backtest(
            values,
            lambda train, horizon: arima_forecast(
                train, horizon=horizon
            ),
            initial_train_size=INITIAL_TRAIN_SIZE,
            horizon=HORIZON,
            step=STEP,
        )

        predictions["equipment_id"] = equipment_id
        all_predictions.append(predictions)

        metrics = calculate_metrics(
            predictions["actual"],
            predictions["predicted"],
        )
        metrics["equipment_id"] = equipment_id
        all_metrics.append(metrics)

        print(f"{equipment_id}: {metrics}")

    predictions_df = pd.concat(all_predictions, ignore_index=True)
    metrics_df = pd.DataFrame(all_metrics)

    overall = calculate_metrics(
        predictions_df["actual"],
        predictions_df["predicted"],
    )
    overall["equipment_id"] = "ALL_EQUIPMENT"
    metrics_df = pd.concat(
        [metrics_df, pd.DataFrame([overall])],
        ignore_index=True,
    )

    metrics_df.to_csv("reports/arima_metrics.csv", index=False)
    predictions_df.to_csv("reports/arima_predictions.csv", index=False)

    print("\nOverall ARIMA metrics:")
    print(overall)
    print(f"\nForecast records: {len(predictions_df)}")


if __name__ == "__main__":
    main()

