from pathlib import Path

import pandas as pd

from energy_forecasting.evaluation.peak_demand import (
    calculate_daily_peak,
    calculate_peak_equipment_contribution,
    calculate_plant_demand,
    get_top_demand_peaks,
)


def main():
    input_path = Path("data/raw/meter_readings.csv")
    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)

    df = pd.read_csv(input_path, parse_dates=["timestamp"])

    plant_demand = calculate_plant_demand(df)
    peak_row = plant_demand.loc[plant_demand["plant_demand_kw"].idxmax()]
    peak_timestamp = peak_row["timestamp"]
    peak_value = peak_row["plant_demand_kw"]

    daily_peak = calculate_daily_peak(plant_demand)
    equipment_contribution = calculate_peak_equipment_contribution(
        df, peak_timestamp, peak_value
    )
    top_peaks = get_top_demand_peaks(plant_demand)

    plant_demand.to_csv(output_dir / "plant_hourly_demand.csv", index=False)
    daily_peak.to_csv(output_dir / "daily_peak_demand.csv", index=False)
    equipment_contribution.to_csv(
        output_dir / "peak_equipment_contribution.csv", index=False
    )
    top_peaks.to_csv(output_dir / "top_10_demand_peaks.csv", index=False)

    print("\nOVERALL PLANT PEAK DEMAND")
    print(f"Timestamp: {peak_timestamp}")
    print(f"Peak demand: {peak_value:.2f} kW")

    print("\nEQUIPMENT CONTRIBUTION AT PEAK")
    print(equipment_contribution.round(2).to_string(index=False))

    print("\nTOP 10 PEAK DEMAND TIMESTAMPS")
    display_peaks = top_peaks.copy()
    display_peaks["plant_demand_kw"] = display_peaks["plant_demand_kw"].round(2)
    print(display_peaks.to_string(index=False))

    print("\nSaved peak demand reports in reports/")


if __name__ == "__main__":
    main()
