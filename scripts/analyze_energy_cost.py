from pathlib import Path

import pandas as pd

from energy_forecasting.evaluation.energy_cost import (
    analyze_department_cost,
    analyze_equipment_cost,
    analyze_tariff_cost,
)

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "raw" / "meter_readings.csv"
REPORT_DIR = ROOT / "reports"


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(DATA_PATH)

    equipment_cost = analyze_equipment_cost(df)
    department_cost = analyze_department_cost(df)
    tariff_cost = analyze_tariff_cost(df)

    equipment_cost.to_csv(
        REPORT_DIR / "equipment_energy_cost.csv", index=False
    )
    department_cost.to_csv(
        REPORT_DIR / "department_energy_cost.csv", index=False
    )
    tariff_cost.to_csv(
        REPORT_DIR / "tariff_energy_cost.csv", index=False
    )

    print("\nEQUIPMENT-WISE ENERGY COST")
    print(equipment_cost.to_string(index=False))

    print("\nDEPARTMENT-WISE ENERGY COST")
    print(department_cost.to_string(index=False))

    print("\nTARIFF-WISE ENERGY COST")
    print(tariff_cost.to_string(index=False))

    print(f"\nTotal plant energy cost: INR {df['energy_cost_inr'].sum():,.2f}")
    print(f"\nReports saved to: {REPORT_DIR}")


if __name__ == "__main__":
    main()
