import numpy as np
import pandas as pd
from statsmodels.tsa.arima.model import ARIMA


def arima_forecast(
    history: pd.Series,
    horizon: int = 24,
    order: tuple[int, int, int] = (1, 1, 0),
) -> np.ndarray:
    """Fit an ARIMA model and forecast future hourly energy consumption."""

    values = pd.to_numeric(history, errors="coerce")

    if values.isna().any() or not np.isfinite(values).all():
        raise ValueError("History must contain finite numeric values.")

    if (values < 0).any():
        raise ValueError("Energy readings cannot be negative.")

    if len(values) < 30:
        raise ValueError("At least 30 historical readings are required.")

    if horizon < 1:
        raise ValueError("Horizon must be at least 1.")

    if len(order) != 3 or any(
        not isinstance(value, int) or value < 0 for value in order
    ):
        raise ValueError("ARIMA order must contain three non-negative integers.")

    model = ARIMA(values.astype(float), order=order)
    fitted_model = model.fit()

    predictions = np.asarray(
        fitted_model.forecast(steps=horizon),
        dtype=float,
    )

    return np.maximum(predictions, 0.0)

