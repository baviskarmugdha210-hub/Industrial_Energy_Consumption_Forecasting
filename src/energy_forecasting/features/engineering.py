import numpy as np
import pandas as pd


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create leakage-safe time-series features for each equipment."""

    required = {"timestamp", "equipment_id", "energy_kwh"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"])

    result = result.sort_values(
        ["equipment_id", "timestamp"]
    ).reset_index(drop=True)

    grouped = result.groupby("equipment_id", sort=False)["energy_kwh"]

    # Historical consumption features.
    for lag in [1, 24, 168]:
        result[f"energy_lag_{lag}h"] = grouped.shift(lag)

    # Rolling averages use only observations before the current timestamp.
    for window in [24, 168]:
        result[f"energy_rolling_mean_{window}h"] = (
            result.groupby("equipment_id", sort=False)["energy_kwh"]
            .transform(
                lambda series: series.shift(1).rolling(
                    window=window,
                    min_periods=window,
                ).mean()
            )
        )

    # Calendar features.
    hour = result["timestamp"].dt.hour
    weekday = result["timestamp"].dt.day_of_week

    result["hour"] = hour
    result["day_of_week"] = weekday
    result["day_of_month"] = result["timestamp"].dt.day
    result["month"] = result["timestamp"].dt.month
    result["is_weekend"] = (weekday >= 5).astype(int)

    # Cyclical time features.
    result["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    result["hour_cos"] = np.cos(2 * np.pi * hour / 24)

    result["weekday_sin"] = np.sin(2 * np.pi * weekday / 7)
    result["weekday_cos"] = np.cos(2 * np.pi * weekday / 7)

    # Operating and tariff features.
    if "is_operating" in result.columns:
        result["is_operating"] = result["is_operating"].astype(int)

    if "production_units" in result.columns:
        result["production_units"] = result["production_units"].fillna(0)

    if "tariff_rate_inr_kwh" in result.columns:
        result["tariff_rate_inr_kwh"] = pd.to_numeric(
            result["tariff_rate_inr_kwh"],
            errors="coerce",
        )

    if "tariff_period" in result.columns:
        result["is_peak_tariff"] = (
            result["tariff_period"] == "peak"
        ).astype(int)

        result["is_off_peak_tariff"] = (
            result["tariff_period"] == "off_peak"
        ).astype(int)

    return result

