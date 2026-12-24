import numpy as np
import pandas as pd
import pytest
from lightgbm import LGBMRegressor

from energy_forecasting.models.lightgbm_forecaster import (
    FEATURE_COLUMNS,
    recursive_lightgbm_forecast,
    train_lightgbm,
)


def create_history(hours=240):
    timestamps = pd.date_range(
        "2025-01-01",
        periods=hours,
        freq="h",
    )

    energy = (
        40
        + 8 * np.sin(2 * np.pi * np.arange(hours) / 24)
        + 2 * np.sin(2 * np.pi * np.arange(hours) / 168)
    )

    return pd.DataFrame({
        "timestamp": timestamps,
        "equipment_id": "COMP-01",
        "energy_kwh": energy,
    })


def test_trains_lightgbm_model():
    history = create_history()

    model = train_lightgbm(history)

    assert isinstance(model, LGBMRegressor)
    assert len(model.feature_name_) == len(FEATURE_COLUMNS)


def test_recursive_forecast_returns_requested_horizon():
    history = create_history()
    model = train_lightgbm(history)

    forecasts = recursive_lightgbm_forecast(
        model,
        history,
        horizon=24,
    )

    assert len(forecasts) == 24
    assert np.isfinite(forecasts).all()
    assert (forecasts >= 0).all()


def test_recursive_forecast_does_not_modify_history():
    history = create_history()
    original = history.copy(deep=True)
    model = train_lightgbm(history)

    recursive_lightgbm_forecast(model, history, horizon=24)

    pd.testing.assert_frame_equal(history, original)


def test_rejects_invalid_horizon():
    history = create_history()
    model = train_lightgbm(history)

    with pytest.raises(ValueError, match="Horizon"):
        recursive_lightgbm_forecast(model, history, horizon=0)


def test_rejects_insufficient_training_history():
    history = create_history(hours=168)

    with pytest.raises(ValueError, match="169"):
        train_lightgbm(history)


def test_rejects_discontinuous_timestamps():
    history = create_history()
    history.loc[100:, "timestamp"] += pd.Timedelta(hours=1)

    with pytest.raises(ValueError, match="continuous"):
        train_lightgbm(history)


def test_rejects_multiple_equipment_units():
    history = create_history()
    history.loc[0, "equipment_id"] = "PUMP-01"

    with pytest.raises(ValueError, match="exactly one"):
        train_lightgbm(history)

