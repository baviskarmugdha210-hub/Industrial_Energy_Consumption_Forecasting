import numpy as np
import pandas as pd


def _validate_cost_data(df: pd.DataFrame, required_columns: list[str]) -> None:
    missing = set(required_columns) - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Input data cannot be empty.")

    numeric_columns = [
        column
        for column in ["energy_kwh", "energy_cost_inr", "tariff_rate_inr_kwh"]
        if column in required_columns
    ]

    for column in numeric_columns:
        values = pd.to_numeric(df[column], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            raise ValueError(f"{column} must contain finite numeric values.")
        if (values < 0).any():
            raise ValueError(f"{column} must be non-negative.")


def _add_cost_contribution(result: pd.DataFrame) -> pd.DataFrame:
    total_cost = result["total_cost_inr"].sum()

    if total_cost > 0:
        result["cost_contribution_pct"] = (
            result["total_cost_inr"] / total_cost * 100
        )
    else:
        result["cost_contribution_pct"] = 0.0

    return result


def analyze_equipment_cost(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "equipment_id",
        "department",
        "energy_kwh",
        "energy_cost_inr",
    ]
    _validate_cost_data(df, required)

    result = (
        df.groupby(["equipment_id", "department"], as_index=False)
        .agg(
            total_energy_kwh=("energy_kwh", "sum"),
            total_cost_inr=("energy_cost_inr", "sum"),
            average_hourly_cost_inr=("energy_cost_inr", "mean"),
            readings=("energy_cost_inr", "count"),
        )
    )

    result = _add_cost_contribution(result)
    return result.sort_values("total_cost_inr", ascending=False).reset_index(
        drop=True
    )


def analyze_department_cost(df: pd.DataFrame) -> pd.DataFrame:
    required = ["department", "energy_kwh", "energy_cost_inr"]
    _validate_cost_data(df, required)

    result = (
        df.groupby("department", as_index=False)
        .agg(
            total_energy_kwh=("energy_kwh", "sum"),
            total_cost_inr=("energy_cost_inr", "sum"),
            average_hourly_cost_inr=("energy_cost_inr", "mean"),
            equipment_count=("equipment_id", "nunique")
            if "equipment_id" in df.columns
            else ("department", "count"),
        )
    )

    result = _add_cost_contribution(result)
    return result.sort_values("total_cost_inr", ascending=False).reset_index(
        drop=True
    )


def analyze_tariff_cost(df: pd.DataFrame) -> pd.DataFrame:
    required = [
        "tariff_period",
        "tariff_rate_inr_kwh",
        "energy_kwh",
        "energy_cost_inr",
    ]
    _validate_cost_data(df, required)

    result = (
        df.groupby("tariff_period", as_index=False)
        .agg(
            total_energy_kwh=("energy_kwh", "sum"),
            total_cost_inr=("energy_cost_inr", "sum"),
            average_tariff_rate_inr_kwh=("tariff_rate_inr_kwh", "mean"),
            average_hourly_cost_inr=("energy_cost_inr", "mean"),
            readings=("energy_cost_inr", "count"),
        )
    )

    result = _add_cost_contribution(result)
    return result.sort_values("total_cost_inr", ascending=False).reset_index(
        drop=True
    )
