import pandas as pd

REQUIRED_COLUMNS = {
    "timestamp",
    "meter_id",
    "equipment_id",
    "energy_kwh",
    "power_kw",
}


def validate_meter_readings(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and standardize industrial electricity meter readings."""

    missing = REQUIRED_COLUMNS - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()

    result["timestamp"] = pd.to_datetime(
        result["timestamp"], errors="coerce"
    )

    if result["timestamp"].isna().any():
        raise ValueError("Invalid or missing timestamps found.")

    for column in ["energy_kwh", "power_kw"]:
        result[column] = pd.to_numeric(result[column], errors="coerce")

        if result[column].isna().any():
            raise ValueError(f"Invalid values found in {column}.")

        if (result[column] < 0).any():
            raise ValueError(f"Negative values found in {column}.")

    for column in ["meter_id", "equipment_id"]:
        if result[column].isna().any():
            raise ValueError(f"Missing identifiers in {column}.")

    if result.duplicated(subset=["timestamp", "meter_id"]).any():
        raise ValueError("Duplicate timestamp and meter_id combinations found.")

    return result.sort_values(
        ["meter_id", "timestamp"]
    ).reset_index(drop=True)
