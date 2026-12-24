import numpy as np
import pandas as pd
import pytest

from energy_forecasting.evaluation.backtesting import rolling_origin_backtest
from energy_forecasting.evaluation.metrics import calculate_metrics


def test_calculates_metrics():
    result = calculate_metrics([10, 20, 30], [12, 18, 33])

    assert result["MAE"] == pytest.approx(7 / 3)
    assert result["RMSE"] == pytest.approx(np.sqrt(17 / 3))
    assert result["MAPE"] == pytest.approx(
        np.mean([0.2, 0.1, 0.1]) * 100
    )


def test_mape_ignores_zero_actual_values():
    result = calculate_metrics([0, 10], [5, 12])

    assert result["MAPE"] == pytest.approx(20)


def test_mape_is_nan_when_all_actual_values_are_zero():
    result = calculate_metrics([0, 0], [1, 2])

    assert np.isnan(result["MAPE"])


def test_rejects_mismatched_metric_lengths():
    with pytest.raises(ValueError):
        calculate_metrics([10, 20], [10])


def test_rolling_origin_expands_training_window():
    values = pd.Series(range(1, 21))

    def forecast_fn(train, horizon):
        return [train.iloc[-1]] * horizon

    result = rolling_origin_backtest(
        values,
        forecast_fn,
        initial_train_size=10,
        horizon=3,
        step=3,
    )

    assert result["origin"].unique().tolist() == [10, 13, 16]
    assert len(result) == 9


def test_forecasts_only_use_training_data():
    values = pd.Series(range(1, 16))
    training_sizes = []

    def forecast_fn(train, horizon):
        training_sizes.append(len(train))
        return [train.iloc[-1]] * horizon

    rolling_origin_backtest(
        values,
        forecast_fn,
        initial_train_size=8,
        horizon=2,
        step=2,
    )

    assert training_sizes == [8, 10, 12]


def test_rejects_incorrect_forecast_length():
    values = pd.Series(range(1, 11))

    with pytest.raises(ValueError):
        rolling_origin_backtest(
            values,
            lambda train, horizon: [1],
            initial_train_size=5,
            horizon=2,
        )


def test_rejects_missing_values():
    values = pd.Series([1, 2, np.nan, 4, 5])

    with pytest.raises(ValueError):
        rolling_origin_backtest(
            values,
            lambda train, horizon: [1] * horizon,
            initial_train_size=3,
            horizon=1,
        )

def test_calculates_wape():
    result = calculate_metrics([10, 20, 30], [12, 18, 33])

    assert result["WAPE"] == pytest.approx(7 / 60 * 100)


def test_calculates_smape():
    result = calculate_metrics([10, 20], [12, 18])

    assert result["sMAPE"] == pytest.approx(
        np.mean([4 / 22, 4 / 38]) * 100
    )


def test_wape_is_nan_when_actual_total_is_zero():
    result = calculate_metrics([0, 0], [1, 2])

    assert np.isnan(result["WAPE"])
