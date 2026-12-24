import pandas as pd
import pytest

from energy_forecasting.data.ingestion import load_meter_readings


def test_load_valid_csv(tmp_path):
    data = pd.DataFrame({
        "timestamp": ["2025-01-01 00:00:00"],
        "meter_id": ["MTR-01"],
        "energy_kwh": [25.5],
    })

    file_path = tmp_path / "readings.csv"
    data.to_csv(file_path, index=False)

    result = load_meter_readings(file_path)

    assert len(result) == 1
    assert result.loc[0, "meter_id"] == "MTR-01"


def test_missing_file():
    with pytest.raises(FileNotFoundError):
        load_meter_readings("missing_file.csv")


def test_unsupported_file_format(tmp_path):
    file_path = tmp_path / "readings.xlsx"
    file_path.touch()

    with pytest.raises(ValueError, match="Only CSV"):
        load_meter_readings(file_path)


def test_empty_csv(tmp_path):
    file_path = tmp_path / "empty.csv"
    file_path.write_text("")

    with pytest.raises(pd.errors.EmptyDataError):
        load_meter_readings(file_path)
