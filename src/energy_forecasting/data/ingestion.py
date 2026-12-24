from pathlib import Path

import pandas as pd


def load_meter_readings(file_path: str | Path) -> pd.DataFrame:
    """Load industrial meter readings from a CSV file."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() != ".csv":
        raise ValueError("Only CSV files are currently supported.")

    df = pd.read_csv(path)

    if df.empty:
        raise ValueError("The input dataset is empty.")

    return df
