import numpy as np
import pandas as pd
import pytest

from energy_forecasting.models.arima_forecaster import arima_forecast


@pytest.fixture
def history():
    rng = np.random.default_rng(42)
    values = 20 + np.sin(np.arange(200) * 2 * np.pi / 24)
    values += rng.normal(0, 0.5, 200)
    return pd.Series(np.maximum(values, 0))


def test_arima_forecast_returns_requested_horizon(history):
    predictions = arima_forecast(history, horizon=24)
    assert len(predictions) == 24


def test_arima_forecast_returns_finite_nonnegative_values(history):
    predictions = arima_forecast(history, horizon=24)
    assert np.isfinite(predictions).all()
    assert (predictions >= 0).all()


def test_arima_rejects_insufficient_history():
    with pytest.raises(ValueError, match="30 historical"):
        arima_forecast(pd.Series([1.0] * 20))


def test_arima_rejects_invalid_horizon(history):
    with pytest.raises(ValueError, match="Horizon"):
        arima_forecast(history, horizon=0)


def test_arima_rejects_negative_values():
    values = pd.Series([10.0] * 40 + [-1.0])
    with pytest.raises(ValueError, match="negative"):
        arima_forecast(values)


def test_arima_rejects_missing_values():
    values = pd.Series([10.0] * 40 + [np.nan])
    with pytest.raises(ValueError, match="finite numeric"):
        arima_forecast(values)
