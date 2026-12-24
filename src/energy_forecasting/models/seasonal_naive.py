import numpy as np
import pandas as pd


def seasonal_naive_forecast(
    train: pd.Series,
    horizon: int,
    seasonal_period: int = 24,
) -> np.ndarray:
    """Forecast by repeating the most recent seasonal cycle."""

    if not isinstance(train, pd.Series):
        train = pd.Series(train)

    if train.empty:
        raise ValueError("Training data cannot be empty.")

    if horizon <= 0:
        raise ValueError("Forecast horizon must be positive.")

    if seasonal_period <= 0:
        raise ValueError("Seasonal period must be positive.")

    if len(train) < seasonal_period:
        raise ValueError("Insufficient data for the seasonal period.")

    values = pd.to_numeric(train, errors="raise").to_numpy(dtype=float)

    if not np.isfinite(values).all():
        raise ValueError("Training data must contain finite values.")

    last_season = values[-seasonal_period:]

    return np.resize(last_season, horizon)
