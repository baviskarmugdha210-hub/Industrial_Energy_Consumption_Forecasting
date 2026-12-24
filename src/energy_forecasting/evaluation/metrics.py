import numpy as np


def calculate_metrics(actual, predicted):
    """Calculate MAE, RMSE, MAPE, WAPE and sMAPE."""

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    if actual.ndim != 1 or predicted.ndim != 1:
        raise ValueError("Actual and predicted values must be one-dimensional.")

    if len(actual) == 0 or len(actual) != len(predicted):
        raise ValueError("Actual and predicted values must have equal nonzero lengths.")

    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("Actual and predicted values must be finite.")

    errors = actual - predicted
    absolute_errors = np.abs(errors)

    mae = np.mean(absolute_errors)
    rmse = np.sqrt(np.mean(errors**2))

    nonzero_actual = actual != 0

    mape = (
        np.mean(
            absolute_errors[nonzero_actual]
            / np.abs(actual[nonzero_actual])
        ) * 100
        if nonzero_actual.any()
        else np.nan
    )

    total_actual = np.sum(np.abs(actual))

    wape = (
        np.sum(absolute_errors) / total_actual * 100
        if total_actual != 0
        else np.nan
    )

    smape_denominator = np.abs(actual) + np.abs(predicted)
    valid_smape = smape_denominator != 0

    smape = (
        np.mean(
            2 * absolute_errors[valid_smape]
            / smape_denominator[valid_smape]
        ) * 100
        if valid_smape.any()
        else np.nan
    )

    return {
        "MAE": float(mae),
        "RMSE": float(rmse),
        "MAPE": float(mape),
        "WAPE": float(wape),
        "sMAPE": float(smape),
    }
