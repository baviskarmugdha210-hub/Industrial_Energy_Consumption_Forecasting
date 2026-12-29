import pandas as pd
import pytest

from energy_forecasting.evaluation.peak_demand import (
    calculate_daily_peak,
    calculate_peak_equipment_contribution,
    calculate_plant_demand,
    get_top_demand_peaks,
)


@pytest.fixture
def sample_data():
    return pd.DataFrame({
        "timestamp": pd.to_datetime([
            "2025-01-01 10:00",
            "2025-01-01 10:00",
            "2025-01-01 11:00",
            "2025-01-01 11:00",
            "2025-01-02 10:00",
        ]),
        "equipment_id": ["CNC-01", "FURN-01", "CNC-01", "FURN-01", "CNC-01"],
        "power_kw": [30, 50, 40, 60, 35],
    })


def test_calculates_plant_demand(sample_data):
    result = calculate_plant_demand(sample_data)
    assert result["plant_demand_kw"].tolist() == [80, 100, 35]


def test_calculates_daily_peak(sample_data):
    demand = calculate_plant_demand(sample_data)
    result = calculate_daily_peak(demand)
    assert result["daily_peak_demand_kw"].tolist() == [100, 35]


def test_calculates_equipment_contribution(sample_data):
    result = calculate_peak_equipment_contribution(
        sample_data,
        pd.Timestamp("2025-01-01 11:00"),
        100,
    )
    assert result.iloc[0]["equipment_id"] == "FURN-01"
    assert result.iloc[0]["contribution_pct"] == 60


def test_gets_top_demand_peaks(sample_data):
    demand = calculate_plant_demand(sample_data)
    result = get_top_demand_peaks(demand, top_n=2)
    assert result["plant_demand_kw"].tolist() == [100, 80]


def test_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        calculate_plant_demand(pd.DataFrame({"power_kw": [10]}))


def test_rejects_negative_power(sample_data):
    sample_data.loc[0, "power_kw"] = -10
    with pytest.raises(ValueError, match="non-negative"):
        calculate_plant_demand(sample_data)


def test_rejects_invalid_top_n(sample_data):
    demand = calculate_plant_demand(sample_data)
    with pytest.raises(ValueError, match="top_n"):
        get_top_demand_peaks(demand, top_n=0)


def test_rejects_zero_peak_demand(sample_data):
    with pytest.raises(ValueError, match="greater than zero"):
        calculate_peak_equipment_contribution(
            sample_data,
            pd.Timestamp("2025-01-01 10:00"),
            0,
        )
