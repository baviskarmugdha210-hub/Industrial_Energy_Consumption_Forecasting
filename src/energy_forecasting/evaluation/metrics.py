import numpy as np


def calculate_metrics(actual, predicted):
    """Calculate MAE, RMSE and MAPE for forecast results."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Actual and predicted values must be one-dimensional.")

    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have equal nonzero lengths.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be finite.")

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors**2))

    nonzero_actual = actual != 0

    if nonzero_actual.any():
        mape = np.mean(
            np.abs(errors[nonzero_actual] / actual[nonzero_actual])
        ) * 100
    else:
        mape = np.nan

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape),
    }
