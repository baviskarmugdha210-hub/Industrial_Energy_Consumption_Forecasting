from pathlib import Path

import pandas as pd

from energy_forecasting.evaluation.metrics import calculate_metrics

ROOT = Path(__file__).resolve().parents[1]

READINGS = ROOT / "data" / "processed" / "meter_readings.csv"
PREDICTIONS = ROOT / "reports" / "seasonal_naive_predictions.csv"
OUTPUT = ROOT / "reports" / "operating_performance.csv"


def main():
    readings = pd.read_csv(READINGS)
    predictions = pd.read_csv(PREDICTIONS)

    readings["timestamp"] = pd.to_datetime(readings["timestamp"])
    predictions["timestamp"] = pd.to_datetime(predictions["timestamp"])

    actual_status = readings[
        ["timestamp", "equipment_id", "is_operating"]
    ]

    results = predictions.merge(
        actual_status,
        on=["timestamp", "equipment_id"],
        how="left",
        validate="many_to_one",
    )

    if results["is_operating"].isna().any():
        raise ValueError("Some predictions could not be matched to operating status.")

    if not results["is_operating"].isin([0, 1]).all():
        raise ValueError("Unexpected values found in is_operating.")

    results["operating_status"] = results["is_operating"].map({
        1: "Operating",
        0: "Not operating",
    })

    rows = []

    for (equipment_id, status), group in results.groupby(
        ["equipment_id", "operating_status"]
    ):
        metrics = calculate_metrics(group["actual"], group["predicted"])

        rows.append({
            "equipment_id": equipment_id,
            "operating_status": status,
            "forecast_records": len(group),
            **metrics,
        })

    for status, group in results.groupby("operating_status"):
        metrics = calculate_metrics(group["actual"], group["predicted"])

        rows.append({
            "equipment_id": "ALL_EQUIPMENT",
            "operating_status": status,
            "forecast_records": len(group),
            **metrics,
        })

    report = pd.DataFrame(rows).sort_values(
        ["equipment_id", "operating_status"]
    )

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT, index=False)

    print("\nOperating vs non-operating benchmark:")
    print(report.to_string(index=False))
    print(f"\nReport saved: {OUTPUT}")


if __name__ == "__main__":
    main()
