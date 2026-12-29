import pandas as pd
import pytest

from energy_forecasting.evaluation.energy_cost import (
    analyze_department_cost,
    analyze_equipment_cost,
    analyze_tariff_cost,
)


@pytest.fixture
def sample_cost_data():
    return pd.DataFrame(
        {
            "equipment_id": ["CNC-01", "CNC-01", "FURN-01", "FURN-01"],
            "department": ["Production", "Production", "Processing", "Processing"],
            "tariff_period": ["Peak", "Off-Peak", "Peak", "Off-Peak"],
            "energy_kwh": [10.0, 20.0, 30.0, 40.0],
            "energy_cost_inr": [100.0, 160.0, 300.0, 320.0],
            "tariff_rate_inr_kwh": [10.0, 8.0, 10.0, 8.0],
        }
    )


def test_equipment_cost_summary(sample_cost_data):
    result = analyze_equipment_cost(sample_cost_data)

    assert len(result) == 2
    assert result.iloc[0]["equipment_id"] == "FURN-01"
    assert result.iloc[0]["total_cost_inr"] == 620.0
    assert result.iloc[1]["total_cost_inr"] == 260.0


def test_equipment_cost_contribution(sample_cost_data):
    result = analyze_equipment_cost(sample_cost_data)

    assert result["cost_contribution_pct"].sum() == pytest.approx(100.0)


def test_department_cost_summary(sample_cost_data):
    result = analyze_department_cost(sample_cost_data)

    assert len(result) == 2
    assert result.iloc[0]["department"] == "Processing"
    assert result.iloc[0]["total_cost_inr"] == 620.0
    assert result.iloc[0]["equipment_count"] == 1


def test_tariff_cost_summary(sample_cost_data):
    result = analyze_tariff_cost(sample_cost_data)

    assert len(result) == 2
    assert result.iloc[0]["tariff_period"] == "Off-Peak"
    assert result.iloc[0]["total_cost_inr"] == 480.0
    assert result.iloc[1]["total_cost_inr"] == 400.0


def test_tariff_average_rate(sample_cost_data):
    result = analyze_tariff_cost(sample_cost_data)

    peak = result.loc[result["tariff_period"] == "Peak"].iloc[0]
    assert peak["average_tariff_rate_inr_kwh"] == pytest.approx(10.0)


def test_rejects_missing_equipment_columns(sample_cost_data):
    data = sample_cost_data.drop(columns=["equipment_id"])

    with pytest.raises(ValueError, match="Missing required columns"):
        analyze_equipment_cost(data)


def test_rejects_negative_energy_cost(sample_cost_data):
    sample_cost_data.loc[0, "energy_cost_inr"] = -10

    with pytest.raises(ValueError, match="non-negative"):
        analyze_equipment_cost(sample_cost_data)


def test_rejects_missing_tariff_columns(sample_cost_data):
    data = sample_cost_data.drop(columns=["tariff_period"])

    with pytest.raises(ValueError, match="Missing required columns"):
        analyze_tariff_cost(data)


def test_rejects_empty_data(sample_cost_data):
    data = sample_cost_data.iloc[0:0]

    with pytest.raises(ValueError, match="cannot be empty"):
        analyze_department_cost(data)

