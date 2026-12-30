import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


def detect_energy_only_isolation_forest(
    df: pd.DataFrame,
    contamination: float = 0.002,
    random_state: int = 42,
) -> pd.DataFrame:
    """Detect energy consumption outliers per equipment and operating status."""

    required = {"equipment_id", "is_operating", "energy_kwh"}
    missing = required.difference(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Input dataframe cannot be empty.")

    if not 0 < contamination <= 0.5:
        raise ValueError("Invalid contamination value.")

    result = df.copy()
    result["energy_isolation_score"] = np.nan
    result["energy_isolation_anomaly"] = False

    for (equipment_id, status), group in result.groupby(
        ["equipment_id", "is_operating"], sort=False
    ):
        features = group[["energy_kwh"]].apply(
            pd.to_numeric, errors="raise"
        )

        if not np.isfinite(features.to_numpy()).all():
            raise ValueError(
                f"Non-finite energy values for {equipment_id}, status {status}."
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

        result.loc[group.index, "energy_isolation_score"] = (
            model.decision_function(features)
        )
        result.loc[group.index, "energy_isolation_anomaly"] = (
            model.predict(features) == -1
        )

    result["energy_isolation_anomaly"] = (
        result["energy_isolation_anomaly"].astype(bool)
    )

    return result
