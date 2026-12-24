import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor

from energy_forecasting.features.engineering import create_features

FEATURE_COLUMNS = [
    "energy_lag_1h",
    "energy_lag_24h",
    "energy_lag_168h",
    "energy_rolling_mean_24h",
    "energy_rolling_mean_168h",
    "hour",
    "day_of_week",
    "day_of_month",
    "month",
    "is_weekend",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
]


def _validate_history(history: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "equipment_id", "energy_kwh"}
    missing = required - set(history.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = history[["timestamp", "equipment_id", "energy_kwh"]].copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"])
    result["energy_kwh"] = pd.to_numeric(
        result["energy_kwh"], errors="coerce"
    )

    if result.isna().any().any():
        raise ValueError("History contains missing or invalid values.")

    if result["equipment_id"].nunique() != 1:
        raise ValueError("History must contain exactly one equipment unit.")

    result = result.sort_values("timestamp").reset_index(drop=True)

    if result["timestamp"].duplicated().any():
        raise ValueError("History contains duplicate timestamps.")

    if not np.isfinite(result["energy_kwh"]).all():
        raise ValueError("Energy readings must be finite.")

    if (result["energy_kwh"] < 0).any():
        raise ValueError("Energy readings cannot be negative.")

    if len(result) > 1:
        differences = result["timestamp"].diff().dropna()

        if not differences.eq(pd.Timedelta(hours=1)).all():
            raise ValueError("History must contain continuous hourly readings.")

    return result


def train_lightgbm(history: pd.DataFrame) -> LGBMRegressor:
    """Train a one-hour-ahead LightGBM model for one equipment unit."""

    history = _validate_history(history)

    if len(history) <= 168:
        raise ValueError("At least 169 hourly readings are required.")

    training_data = create_features(history)
    training_data = training_data.dropna(
        subset=FEATURE_COLUMNS + ["energy_kwh"]
    )

    if training_data.empty:
        raise ValueError("No valid training records after feature creation.")

    model = LGBMRegressor(
        objective="regression",
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        random_state=42,
        n_jobs=-1,
        verbosity=-1,
    )

    model.fit(
        training_data[FEATURE_COLUMNS],
        training_data["energy_kwh"],
    )

    return model


def recursive_lightgbm_forecast(
    model: LGBMRegressor,
    history: pd.DataFrame,
    horizon: int = 24,
) -> np.ndarray:
    """Generate recursive forecasts using only historical and predicted values."""

    history = _validate_history(history)

    if horizon < 1:
        raise ValueError("Horizon must be at least 1.")

    if len(history) < 168:
        raise ValueError("At least 168 historical readings are required.")

    working_history = history.copy()
    forecasts = []

    for _ in range(horizon):
        next_timestamp = (
            working_history["timestamp"].iloc[-1]
            + pd.Timedelta(hours=1)
        )

        next_row = pd.DataFrame({
            "timestamp": [next_timestamp],
            "equipment_id": [working_history["equipment_id"].iloc[0]],
            "energy_kwh": [np.nan],
        })

        feature_data = create_features(
            pd.concat([working_history, next_row], ignore_index=True)
        )

        features = feature_data.iloc[[-1]][FEATURE_COLUMNS]

        prediction = float(model.predict(features)[0])
        prediction = max(0.0, prediction)

        forecasts.append(prediction)

        working_history = pd.concat(
            [
                working_history,
                pd.DataFrame({
                    "timestamp": [next_timestamp],
                    "equipment_id": [
                        working_history["equipment_id"].iloc[0]
                    ],
                    "energy_kwh": [prediction],
                }),
            ],
            ignore_index=True,
        )

    return np.asarray(forecasts)
