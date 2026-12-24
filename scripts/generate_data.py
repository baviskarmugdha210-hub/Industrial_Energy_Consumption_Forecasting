from pathlib import Path

import numpy as np
import pandas as pd


def generate_data():
    rng = np.random.default_rng(42)

    timestamps = pd.date_range(
        "2025-01-01 00:00:00",
        "2025-12-31 23:00:00",
        freq="h",
    )

    equipment = [
        ("COMP-01", "Air Compressor", "Utilities", 75, "continuous"),
        ("PUMP-01", "Water Pump", "Utilities", 30, "continuous"),
        ("CNC-01", "CNC Machine", "Production", 45, "two_shift"),
        ("CNC-02", "CNC Machine", "Production", 55, "two_shift"),
        ("CONV-01", "Conveyor System", "Material Handling", 22, "two_shift"),
        ("FURN-01", "Industrial Furnace", "Processing", 110, "continuous"),
        ("CHILL-01", "Industrial Chiller", "Utilities", 65, "continuous"),
        ("PACK-01", "Packaging Machine", "Packaging", 18, "two_shift"),
    ]

    rows = []

    for equipment_id, equipment_type, department, rated_kw, schedule in equipment:
        for timestamp in timestamps:
            hour = timestamp.hour
            weekday = timestamp.weekday()

            if schedule == "continuous":
                operating = True
            else:
                operating = weekday < 6 and 7 <= hour < 23

            if operating:
                load_factor = rng.uniform(0.65, 0.90)

                if schedule == "two_shift" and 12 <= hour < 13:
                    load_factor *= 0.55

                production_units = max(
                    0, int(rng.normal(45, 8))
                )
            else:
                load_factor = rng.uniform(0.04, 0.12)
                production_units = 0

            seasonal_factor = (
                1 + 0.08 * np.sin(2 * np.pi * timestamp.day_of_year / 365)
            )

            ambient_temp = (
                27
                + 7 * np.sin(2 * np.pi * (timestamp.day_of_year - 90) / 365)
                + rng.normal(0, 1.5)
            )

            if equipment_type in ["Industrial Chiller", "Air Compressor"]:
                temperature_factor = max(0.85, 1 + (ambient_temp - 27) * 0.008)
            else:
                temperature_factor = 1.0

            energy_kwh = (
                rated_kw
                * load_factor
                * seasonal_factor
                * temperature_factor
                * rng.normal(1, 0.035)
            )

            power_factor = np.clip(rng.normal(0.94, 0.025), 0.82, 0.99)
            voltage = rng.normal(415, 5)
            power_kw = energy_kwh

            # Time-of-use electricity tariff in INR/kWh.
            if 18 <= hour < 22:
                tariff_rate = 11.0
                tariff_period = "peak"
            elif 0 <= hour < 6:
                tariff_rate = 6.0
                tariff_period = "off_peak"
            else:
                tariff_rate = 8.0
                tariff_period = "normal"

            anomaly_flag = 0
            anomaly_type = "normal"

            # Inject occasional abnormal consumption.
            if rng.random() < 0.002:
                anomaly_flag = 1
                anomaly_type = "consumption_spike"
                energy_kwh *= rng.uniform(1.6, 2.2)
                power_kw = energy_kwh

            energy_cost = energy_kwh * tariff_rate

            rows.append({
                "timestamp": timestamp,
                "plant_id": "PLANT-01",
                "meter_id": f"MTR-{equipment_id}",
                "equipment_id": equipment_id,
                "equipment_type": equipment_type,
                "department": department,
                "operating_schedule": schedule,
                "is_operating": int(operating),
                "production_units": production_units,
                "energy_kwh": round(energy_kwh, 3),
                "power_kw": round(power_kw, 3),
                "rated_power_kw": rated_kw,
                "voltage_v": round(voltage, 2),
                "power_factor": round(power_factor, 3),
                "ambient_temp_c": round(ambient_temp, 2),
                "tariff_period": tariff_period,
                "tariff_rate_inr_kwh": tariff_rate,
                "energy_cost_inr": round(energy_cost, 2),
                "anomaly_flag": anomaly_flag,
                "anomaly_type": anomaly_type,
            })

    df = pd.DataFrame(rows)

    output = Path("data/raw/meter_readings.csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output, index=False)

    print("INDUSTRIAL DATASET GENERATED")
    print(f"Records: {len(df):,}")
    print(f"Equipment: {df['equipment_id'].nunique()}")
    print(f"Date range: {df['timestamp'].min()} to {df['timestamp'].max()}")
    print(f"Total energy: {df['energy_kwh'].sum():,.2f} kWh")
    print(f"Total energy cost: INR {df['energy_cost_inr'].sum():,.2f}")
    print(f"Anomalies: {df['anomaly_flag'].sum():,}")
    print(f"Output: {output}")


if __name__ == "__main__":
    generate_data()

