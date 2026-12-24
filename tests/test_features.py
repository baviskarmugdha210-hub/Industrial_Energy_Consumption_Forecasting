import pandas as pd
import pytest

from energy_forecasting.features.engineering import create_features


@pytest.fixture
def sample_data():
    timestamps = pd.date_range("2025-01-01", periods=200, freq="h")

    return pd.DataFrame({
        "timestamp": list(timestamps) * 2,
        "equipment_id": ["CNC-01"] * 200 + ["PUMP-01"] * 200,
        "energy_kwh": list(range(1, 201)) * 2,
        "is_operating": [1] * 400,
        "production_units": [40] * 400,
        "tariff_period": ["normal"] * 400,
        "tariff_rate_inr_kwh": [8.0] * 400,
    })


def test_creates_lag_features(sample_data):
    result = create_features(sample_data)

    assert "energy_lag_1h" in result.columns
    assert "energy_lag_24h" in result.columns
    assert "energy_lag_168h" in result.columns


def test_lag_values_are_equipment_specific(sample_data):
    result = create_features(sample_data)

    first_equipment = result[
        result["equipment_id"] == "CNC-01"
    ].reset_index(drop=True)

    assert pd.isna(first_equipment.loc[0, "energy_lag_1h"])
    assert first_equipment.loc[1, "energy_lag_1h"] == 1
    assert first_equipment.loc[24, "energy_lag_24h"] == 1


def test_rolling_features_use_previous_values(sample_data):
    result = create_features(sample_data)

    first_equipment = result[
        result["equipment_id"] == "CNC-01"
    ].reset_index(drop=True)

    assert pd.isna(first_equipment.loc[23, "energy_rolling_mean_24h"])
    assert first_equipment.loc[24, "energy_rolling_mean_24h"] == 12.5


def test_creates_calendar_features(sample_data):
    result = create_features(sample_data)

    expected = [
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

    assert all(column in result.columns for column in expected)


def test_creates_operational_features(sample_data):
    result = create_features(sample_data)

    assert "is_operating" in result.columns
    assert "production_units" in result.columns
    assert "is_peak_tariff" in result.columns
    assert "is_off_peak_tariff" in result.columns


def test_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        create_features(pd.DataFrame({"energy_kwh": [10]}))
