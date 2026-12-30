import numpy as np
import pandas as pd
import pytest

from energy_forecasting.anomaly_detection.isolation_forest_energy import (
    detect_energy_only_isolation_forest,
)
from energy_forecasting.anomaly_detection.isolation_forest_status import (
    detect_status_aware_isolation_forest,
)
from energy_forecasting.anomaly_detection.statistical import (
    detect_statistical_anomalies,
)


def make_data(rows=40):
    values = ([9.0, 10.0, 11.0, 10.0] * ((rows + 3) // 4))[:rows]
    return pd.DataFrame({
        "timestamp": pd.date_range("2025-01-01", periods=rows, freq="h"),
        "equipment_id": ["CNC-01"] * rows,
        "is_operating": [1] * rows,
        "energy_kwh": values,
        "production_units": [10.0] * rows,
        "voltage_v": [415.0] * rows,
        "power_factor": [0.95] * rows,
        "ambient_temp_c": [30.0] * rows,
    })


def test_statistical_detector_returns_expected_columns():
    df = make_data()
    df.loc[df.index[-1], "energy_kwh"] = 100.0
    result = detect_statistical_anomalies(
        df, window=24, min_periods=10, threshold=4.0
    )
    assert "statistical_score" in result.columns
    assert "statistical_anomaly" in result.columns
    assert result["statistical_anomaly"].dtype == bool
    assert result.iloc[-1]["statistical_anomaly"]


def test_statistical_detector_rejects_missing_columns():
    with pytest.raises(ValueError, match="Missing required columns"):
        detect_statistical_anomalies(pd.DataFrame({"energy_kwh": [10.0]}))


def test_statistical_detector_rejects_empty_data():
    empty = make_data().iloc[:0]
    with pytest.raises(ValueError, match="cannot be empty"):
        detect_statistical_anomalies(empty)


def test_statistical_detector_rejects_invalid_window():
    with pytest.raises(ValueError, match="window"):
        detect_statistical_anomalies(make_data(), window=10, min_periods=12)


def test_statistical_detector_rejects_invalid_threshold():
    with pytest.raises(ValueError, match="threshold"):
        detect_statistical_anomalies(make_data(), threshold=0)


def test_energy_isolation_forest_returns_expected_columns():
    result = detect_energy_only_isolation_forest(make_data())
    assert "energy_isolation_score" in result.columns
    assert "energy_isolation_anomaly" in result.columns
    assert result["energy_isolation_anomaly"].dtype == bool
    assert result["energy_isolation_score"].notna().all()


def test_energy_isolation_forest_skips_small_groups():
    result = detect_energy_only_isolation_forest(make_data(rows=5))
    assert result["energy_isolation_score"].isna().all()
    assert not result["energy_isolation_anomaly"].any()


def test_energy_isolation_forest_rejects_invalid_contamination():
    with pytest.raises(ValueError, match="contamination"):
        detect_energy_only_isolation_forest(make_data(), contamination=0)


def test_energy_isolation_forest_rejects_nonfinite_energy():
    df = make_data()
    df.loc[0, "energy_kwh"] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        detect_energy_only_isolation_forest(df)


def test_status_isolation_forest_returns_expected_columns():
    result = detect_status_aware_isolation_forest(make_data())
    assert "status_isolation_score" in result.columns
    assert "status_isolation_anomaly" in result.columns
    assert result["status_isolation_anomaly"].dtype == bool
    assert result["status_isolation_score"].notna().all()


def test_status_isolation_forest_skips_small_groups():
    result = detect_status_aware_isolation_forest(make_data(rows=5))
    assert result["status_isolation_score"].isna().all()
    assert not result["status_isolation_anomaly"].any()


def test_status_isolation_forest_rejects_invalid_contamination():
    with pytest.raises(ValueError, match="contamination"):
        detect_status_aware_isolation_forest(make_data(), contamination=0)


def test_status_isolation_forest_rejects_nonfinite_features():
    df = make_data()
    df.loc[0, "voltage_v"] = np.inf
    with pytest.raises(ValueError, match="Non-finite"):
        detect_status_aware_isolation_forest(df)
