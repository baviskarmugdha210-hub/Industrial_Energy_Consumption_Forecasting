import numpy as np
import pandas as pd
import pytest

from energy_forecasting.models.seasonal_naive import seasonal_naive_forecast


def test_forecasts_previous_daily_cycle():
    train = pd.Series(range(1, 49))

    result = seasonal_naive_forecast(train, horizon=24)

    np.testing.assert_array_equal(result, np.arange(25, 49))


def test_repeats_seasonal_cycle_for_longer_horizon():
    train = pd.Series(range(1, 25))

    result = seasonal_naive_forecast(train, horizon=48)

    np.testing.assert_array_equal(
        result,
        np.tile(np.arange(1, 25), 2),
    )


def test_supports_custom_seasonal_period():
    train = pd.Series(range(1, 8))

    result = seasonal_naive_forecast(
        train,
        horizon=3,
        seasonal_period=7,
    )

    np.testing.assert_array_equal(result, [1, 2, 3])


def test_rejects_insufficient_training_data():
    with pytest.raises(ValueError):
        seasonal_naive_forecast(
            pd.Series([1, 2, 3]),
            horizon=2,
            seasonal_period=24,
        )


def test_rejects_invalid_horizon():
    with pytest.raises(ValueError):
        seasonal_naive_forecast(pd.Series(range(24)), horizon=0)


def test_rejects_missing_training_values():
    train = pd.Series([1, 2, np.nan, 4])

    with pytest.raises(ValueError):
        seasonal_naive_forecast(
            train,
            horizon=2,
            seasonal_period=2,
        )
