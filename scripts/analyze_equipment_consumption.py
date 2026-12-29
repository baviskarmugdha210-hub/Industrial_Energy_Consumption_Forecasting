from pathlib import Path

import pandas as pd

from energy_forecasting.evaluation.equipment_consumption import (
    analyze_department_consumption,
    analyze_equipment_consumption,
    analyze_operating_consumption,
)


def main():
    input_path = Path("data/raw/meter_readings.csv")
    output_dir = Path("reports")
    output_dir.mkdir(exist_ok=True)

    df = pd.read_csv(input_path)

    equipment = analyze_equipment_consumption(df)
    departments = analyze_department_consumption(df)
    operating = analyze_operating_consumption(df)

    equipment.to_csv(
        output_dir / "equipment_energy_consumption.csv", index=False
    )
    departments.to_csv(
        output_dir / "department_energy_consumption.csv", index=False
    )
    operating.to_csv(
        output_dir / "operating_energy_consumption.csv", index=False
    )

    print("\nEQUIPMENT-WISE ENERGY CONSUMPTION")
    print(equipment.round(2).to_string(index=False))

    print("\nDEPARTMENT-WISE ENERGY CONSUMPTION")
    print(departments.round(2).to_string(index=False))

    print("\nOPERATING VS NON-OPERATING CONSUMPTION")
    print(operating.round(2).to_string(index=False))

    print("\nSaved equipment consumption reports in reports/")


if __name__ == "__main__":
    main()
