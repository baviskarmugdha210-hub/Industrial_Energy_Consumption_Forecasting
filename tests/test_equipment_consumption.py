import pandas as pd
import pytest

from energy_forecasting.evaluation.equipment_consumption import (
    analyze_department_consumption,
    analyze_equipment_consumption,
    analyze_operating_consumption,
)


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "equipment_id": ["CNC-01", "CNC-01", "FURN-01", "FURN-01"],
        "department": ["Production", "Production", "Processing", "Processing"],
        "energy_kwh": [10, 5, 30, 20],
        "power_kw": [10, 5, 30, 20],
        "is_operating": [1, 0, 1, 1],
    })


def test_equipment_consumption_summary(sample_data):
    result = analyze_equipment_consumption(sample_data)

    assert result.iloc[0]["equipment_id"] == "FURN-01"
    assert result.iloc[0]["total_energy_kwh"] == 50
    assert result.iloc[0]["operating_hours"] == 2


def test_equipment_contribution_percentages(sample_data):
    result = analyze_equipment_consumption(sample_data)

    assert result["plant_energy_contribution_pct"].sum() == pytest.approx(100)


def test_department_consumption(sample_data):
    result = analyze_department_consumption(sample_data)

    assert result.iloc[0]["department"] == "Processing"
    assert result.iloc[0]["total_energy_kwh"] == 50
    assert result["consumption_contribution_pct"].sum() == pytest.approx(100)


def test_operating_consumption(sample_data):
    result = analyze_operating_consumption(sample_data)

    cnc_idle = result[
        (result["equipment_id"] == "CNC-01")
        & (result["is_operating"] == 0)
    ]

    assert cnc_idle.iloc[0]["total_energy_kwh"] == 5
    assert cnc_idle.iloc[0]["readings"] == 1


def test_rejects_missing_equipment_columns(sample_data):
    sample_data = sample_data.drop(columns=["power_kw"])

    with pytest.raises(ValueError, match="Missing required columns"):
        analyze_equipment_consumption(sample_data)


def test_rejects_negative_energy(sample_data):
    sample_data.loc[0, "energy_kwh"] = -10

    with pytest.raises(ValueError, match="non-negative"):
        analyze_equipment_consumption(sample_data)


def test_rejects_invalid_operating_status(sample_data):
    sample_data.loc[0, "is_operating"] = 2

    with pytest.raises(ValueError, match="only 0 or 1"):
        analyze_equipment_consumption(sample_data)


def test_rejects_missing_department_column(sample_data):
    sample_data = sample_data.drop(columns=["department"])

    with pytest.raises(ValueError, match="Missing required columns"):
        analyze_department_consumption(sample_data)
