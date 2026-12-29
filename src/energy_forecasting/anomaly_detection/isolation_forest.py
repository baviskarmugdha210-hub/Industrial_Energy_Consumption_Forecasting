import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FEATURE_COLUMNS = [
    "energy_kwh",
    "is_operating",
    "production_units",
    "voltage_v",
    "power_factor",
    "ambient_temp_c",
]


def detect_isolation_forest_anomalies(
    df: pd.DataFrame,
    contamination: float = 0.002,
    random_state: int = 42,
) -> pd.DataFrame:
    """Detect anomalies independently for each equipment using Isolation Forest."""

    required = {"equipment_id", *FEATURE_COLUMNS}
    missing = required.difference(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Input dataframe cannot be empty.")

    if not 0 < contamination <= 0.5:
        raise ValueError("contamination must be greater than 0 and at most 0.5.")

    result = df.copy()
    result["isolation_score"] = np.nan
    result["isolation_anomaly"] = False

    for equipment_id, group in result.groupby("equipment_id", sort=False):
        features = group[FEATURE_COLUMNS].apply(
            pd.to_numeric, errors="raise"
        )

        if not np.isfinite(features.to_numpy()).all():
            raise ValueError(
                f"Non-finite feature values found for {equipment_id}."
            )

        model = IsolationForest(
            n_estimators=200,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )

        model.fit(features)

        predictions = model.predict(features)
        scores = model.decision_function(features)

        result.loc[group.index, "isolation_score"] = scores
        result.loc[group.index, "isolation_anomaly"] = predictions == -1

    result["isolation_anomaly"] = result["isolation_anomaly"].astype(bool)

    return result
