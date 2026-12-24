import pandas as pd
import pytest

from energy_forecasting.data.validation import validate_meter_readings


def sample_data():
    return pd.DataFrame({
        "timestamp": ["2026-01-01 10:00:00", "2026-01-01 11:00:00"],
        "meter_id": ["M001", "M001"],
        "equipment_id": ["MOTOR_01", "MOTOR_01"],
        "energy_kwh": [12.5, 13.2],
        "power_kw": [15.0, 16.0],
    })


def test_valid_meter_readings():
    result = validate_meter_readings(sample_data())
    assert len(result) == 2
    assert pd.api.types.is_datetime64_any_dtype(result["timestamp"])


def test_missing_column():
    df = sample_data().drop(columns=["energy_kwh"])
    with pytest.raises(ValueError, match="Missing required columns"):
        validate_meter_readings(df)


def test_negative_energy():
    df = sample_data()
    df.loc[0, "energy_kwh"] = -5
    with pytest.raises(ValueError, match="Negative values"):
        validate_meter_readings(df)


def test_duplicate_meter_timestamp():
    df = sample_data()
    df.loc[1, "timestamp"] = df.loc[0, "timestamp"]
    with pytest.raises(ValueError, match="Duplicate"):
        validate_meter_readings(df)


def test_invalid_timestamp():
    df = sample_data()
    df.loc[0, "timestamp"] = "invalid-date"
    with pytest.raises(ValueError, match="Invalid or missing timestamps"):
        validate_meter_readings(df)
