import numpy as np
import pandas as pd


def detect_statistical_anomalies(
    df: pd.DataFrame,
    window: int = 168,
    threshold: float = 4.0,
    min_periods: int = 24,
) -> pd.DataFrame:
    """Detect unusually high energy consumption using rolling robust statistics."""

    required = {
        "timestamp",
        "equipment_id",
        "is_operating",
        "energy_kwh",
    }

    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Input dataframe cannot be empty.")

    if window < 2 or min_periods < 2 or min_periods > window:
        raise ValueError("Require window >= min_periods >= 2.")

    if threshold <= 0:
        raise ValueError("threshold must be positive.")

    result = df.copy()
    result["timestamp"] = pd.to_datetime(
        result["timestamp"], errors="raise"
    )

    if result["timestamp"].isna().any():
        raise ValueError("timestamp cannot contain missing values.")

    if result[["equipment_id", "is_operating"]].isna().any().any():
        raise ValueError("Equipment and operating status cannot be missing.")

    energy = pd.to_numeric(result["energy_kwh"], errors="raise")

    if not np.isfinite(energy).all() or (energy < 0).any():
        raise ValueError("energy_kwh must contain finite nonnegative values.")

    result["energy_kwh"] = energy

    result = result.sort_values(
        ["equipment_id", "is_operating", "timestamp"]
    ).copy()

    group_columns = ["equipment_id", "is_operating"]

    def calculate_scores(group: pd.DataFrame) -> pd.DataFrame:
        values = group["energy_kwh"]

        history = values.shift(1)

        rolling_median = history.rolling(
            window=window,
            min_periods=min_periods,
        ).median()

        absolute_deviation = (history - rolling_median).abs()

        rolling_mad = absolute_deviation.rolling(
            window=window,
            min_periods=min_periods,
        ).median()

        robust_scale = 1.4826 * rolling_mad

        rolling_std = history.rolling(
            window=window,
            min_periods=min_periods,
        ).std()

        scale = robust_scale.where(
            robust_scale > 1e-9,
            rolling_std,
        )

        score = (values - rolling_median) / scale.replace(0, np.nan)

        return pd.DataFrame(
            {
                "statistical_score": score,
                "statistical_anomaly": (
                    (values > rolling_median)
                    & (score > threshold)
                ),
            },
            index=group.index,
        )

    scores = (
        result.groupby(group_columns, group_keys=False, sort=False)
        .apply(calculate_scores)
    )

    result["statistical_score"] = scores["statistical_score"]
    result["statistical_anomaly"] = (
        scores["statistical_anomaly"].fillna(False).astype(bool)
    )

    return result.sort_index()
