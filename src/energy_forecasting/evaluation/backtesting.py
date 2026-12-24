from collections.abc import Callable, Sequence

import numpy as np
import pandas as pd


def rolling_origin_backtest(
    values: pd.Series,
    forecast_fn: Callable[[pd.Series, int], Sequence[float]],
    initial_train_size: int,
    horizon: int,
    step: int | None = None,
) -> pd.DataFrame:
    """Evaluate forecasts using expanding-window rolling-origin backtesting."""

    if not isinstance(values, pd.Series):
        values = pd.Series(values)

    if values.empty:
        raise ValueError("Input time series cannot be empty.")

    if values.isna().any():
        raise ValueError("Input time series cannot contain missing values.")

    values = pd.to_numeric(values, errors="raise").astype(float)

    if not np.isfinite(values.to_numpy()).all():
        raise ValueError("Input time series must contain finite values.")

    if initial_train_size <= 0:
        raise ValueError("Initial training size must be positive.")

    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive.")

    if step is None:
        step = horizon

    if step <= 0:
        raise ValueError("Step must be positive.")

    if initial_train_size + horizon > len(values):
        raise ValueError("Insufficient observations for backtesting.")

    results = []

    for origin in range(
        initial_train_size,
        len(values) - horizon + 1,
        step,
    ):
        train = values.iloc[:origin].copy()
        actual = values.iloc[origin:origin + horizon].to_numpy()

        predicted = np.asarray(
            forecast_fn(train, horizon),
            dtype=float,
        )

        if predicted.ndim != 1 or len(predicted) != horizon:
            raise ValueError(
                f"Forecast function must return exactly {horizon} values."
            )

        if not np.isfinite(predicted).all():
            raise ValueError("Forecast values must be finite.")

        for forecast_step, (actual_value, predicted_value) in enumerate(
            zip(actual, predicted, strict=True),
            start=1,
        ):
            results.append({
                "origin": origin,
                "forecast_step": forecast_step,
                "actual": actual_value,
                "predicted": predicted_value,
            })

    return pd.DataFrame(results)
