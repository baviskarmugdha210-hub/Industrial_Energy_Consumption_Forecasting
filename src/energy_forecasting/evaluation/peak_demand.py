import pandas as pd


def calculate_plant_demand(df: pd.DataFrame) -> pd.DataFrame:
    required = {"timestamp", "equipment_id", "power_kw"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = df.copy()
    result["timestamp"] = pd.to_datetime(result["timestamp"], errors="raise")
    result["power_kw"] = pd.to_numeric(result["power_kw"], errors="raise")

    if result[["timestamp", "power_kw"]].isna().any().any():
        raise ValueError("Timestamp and power_kw cannot contain missing values.")

    if not result["power_kw"].map(lambda x: pd.notna(x) and x >= 0).all():
        raise ValueError("Power readings must be non-negative.")

    return (
        result.groupby("timestamp", as_index=False)["power_kw"]
        .sum()
        .rename(columns={"power_kw": "plant_demand_kw"})
        .sort_values("timestamp")
        .reset_index(drop=True)
    )


def calculate_daily_peak(plant_demand: pd.DataFrame) -> pd.DataFrame:
    result = plant_demand.copy()
    result["date"] = pd.to_datetime(result["timestamp"]).dt.date

    return (
        result.groupby("date", as_index=False)["plant_demand_kw"]
        .max()
        .rename(columns={"plant_demand_kw": "daily_peak_demand_kw"})
    )


def calculate_peak_equipment_contribution(
    df: pd.DataFrame,
    peak_timestamp: pd.Timestamp,
    peak_demand_kw: float,
) -> pd.DataFrame:
    if peak_demand_kw <= 0:
        raise ValueError("Peak demand must be greater than zero.")

    result = (
        df[df["timestamp"] == peak_timestamp]
        .groupby("equipment_id", as_index=False)["power_kw"]
        .sum()
        .rename(columns={"power_kw": "contribution_kw"})
        .sort_values("contribution_kw", ascending=False)
    )

    result["contribution_pct"] = (
        result["contribution_kw"] / peak_demand_kw * 100
    )
    return result.reset_index(drop=True)


def get_top_demand_peaks(
    plant_demand: pd.DataFrame,
    top_n: int = 10,
) -> pd.DataFrame:
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    return (
        plant_demand.nlargest(top_n, "plant_demand_kw")
        .reset_index(drop=True)
    )
