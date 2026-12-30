import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_COLUMNS = [
    "energy_kwh",
    "production_units",
    "voltage_v",
    "power_factor",
    "ambient_temp_c",
]


def detect_status_aware_isolation_forest(
    df: pd.DataFrame,
    contamination: float = 0.002,
    random_state: int = 42,
) -> pd.DataFrame:
    """Detect anomalies using separate models for equipment and operating status."""

    required = {"equipment_id", "is_operating", *FEATURE_COLUMNS}
    missing = required.difference(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Input dataframe cannot be empty.")

    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5.")

    result = df.copy()
    result["status_isolation_score"] = np.nan
    result["status_isolation_anomaly"] = False

    for (equipment_id, operating_status), group in result.groupby(
        ["equipment_id", "is_operating"], sort=False
    ):
        features = group[FEATURE_COLUMNS].apply(
            pd.to_numeric, errors="raise"
        )

        if not np.isfinite(features.to_numpy()).all():
            raise ValueError(
                f"Non-finite feature values found for "
                f"{equipment_id}, operating status {operating_status}."
            )

        if len(group) < 10:
            continue

        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )

        model.fit(features)

        predictions = model.predict(features)
        scores = model.decision_function(features)

        result.loc[group.index, "status_isolation_score"] = scores
        result.loc[group.index, "status_isolation_anomaly"] = (
            predictions == -1
        )

    result["status_isolation_anomaly"] = (
        result["status_isolation_anomaly"].astype(bool)
    )

    return result
