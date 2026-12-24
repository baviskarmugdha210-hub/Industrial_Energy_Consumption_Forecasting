from pathlib import Path

import pandas as pd

from energy_forecasting.data.validation import validate_meter_readings


def preprocess_meter_readings(
    df: pd.DataFrame,
    output_path: str | Path | None = None,
) -> pd.DataFrame:
    """Validate, standardize and prepare industrial meter readings."""

    result = validate_meter_readings(df)

    result["timestamp"] = pd.to_datetime(
        result["timestamp"], errors="raise"
    )

    result = result.sort_values(
        ["equipment_id", "timestamp"]
    ).reset_index(drop=True)

    if output_path is not None:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(path, index=False)

    return result
