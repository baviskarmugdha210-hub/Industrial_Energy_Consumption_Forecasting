import pandas as pd
import pytest

from energy_forecasting.data.preprocessing import preprocess_meter_readings


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "timestamp": [
            "2025-01-01 01:00:00",
            "2025-01-01 00:00:00",
        ],
        "meter_id": ["MTR-01", "MTR-01"],
        "equipment_id": ["CNC-01", "CNC-01"],
        "energy_kwh": [25.0, 20.0],
        "power_kw": [25.0, 20.0],
        "production_units": [40, 35],
    })


def test_preprocessing_sorts_readings(sample_data):
    result = preprocess_meter_readings(sample_data)

    assert result["timestamp"].is_monotonic_increasing


def test_preprocessing_preserves_columns(sample_data):
    result = preprocess_meter_readings(sample_data)

    assert "production_units" in result.columns
    assert "energy_kwh" in result.columns


def test_preprocessing_saves_output(sample_data, tmp_path):
    output = tmp_path / "processed" / "readings.csv"

    preprocess_meter_readings(sample_data, output)

    assert output.exists()
    assert len(pd.read_csv(output)) == 2


def test_preprocessing_rejects_negative_energy(sample_data):
    sample_data.loc[0, "energy_kwh"] = -5

    with pytest.raises(ValueError, match="Negative"):
        preprocess_meter_readings(sample_data)
