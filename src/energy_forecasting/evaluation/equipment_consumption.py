import pandas as pd


def analyze_equipment_consumption(df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "equipment_id",
        "department",
        "energy_kwh",
        "power_kw",
        "is_operating",
    }
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    data = df.copy()

    for column in ["energy_kwh", "power_kw"]:
        data[column] = pd.to_numeric(data[column], errors="raise")

    if data[["energy_kwh", "power_kw"]].isna().any().any():
        raise ValueError("Energy and power values cannot be missing.")

    if (data[["energy_kwh", "power_kw"]] < 0).any().any():
        raise ValueError("Energy and power values must be non-negative.")

    if not data["is_operating"].isin([0, 1]).all():
        raise ValueError("is_operating must contain only 0 or 1.")

    summary = (
        data.groupby(["equipment_id", "department"], as_index=False)
        .agg(
            total_energy_kwh=("energy_kwh", "sum"),
            average_hourly_energy_kwh=("energy_kwh", "mean"),
            maximum_hourly_energy_kwh=("energy_kwh", "max"),
            average_power_kw=("power_kw", "mean"),
            maximum_power_kw=("power_kw", "max"),
            operating_hours=("is_operating", "sum"),
            total_readings=("energy_kwh", "count"),
        )
    )

    summary["operating_percentage"] = (
        summary["operating_hours"] / summary["total_readings"] * 100
    )

    plant_total = summary["total_energy_kwh"].sum()

    summary["plant_energy_contribution_pct"] = (
        summary["total_energy_kwh"] / plant_total * 100
        if plant_total > 0
        else 0.0
    )

    return summary.sort_values(
        "total_energy_kwh", ascending=False
    ).reset_index(drop=True)


def analyze_department_consumption(df: pd.DataFrame) -> pd.DataFrame:
    required = {"department", "energy_kwh"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = (
        df.groupby("department", as_index=False)
        .agg(total_energy_kwh=("energy_kwh", "sum"))
    )

    total = result["total_energy_kwh"].sum()
    result["consumption_contribution_pct"] = (
        result["total_energy_kwh"] / total * 100
        if total > 0
        else 0.0
    )

    return result.sort_values(
        "total_energy_kwh", ascending=False
    ).reset_index(drop=True)


def analyze_operating_consumption(df: pd.DataFrame) -> pd.DataFrame:
    required = {"equipment_id", "is_operating", "energy_kwh"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    return (
        df.groupby(["equipment_id", "is_operating"], as_index=False)
        .agg(
            total_energy_kwh=("energy_kwh", "sum"),
            average_energy_kwh=("energy_kwh", "mean"),
            readings=("energy_kwh", "count"),
        )
    )

