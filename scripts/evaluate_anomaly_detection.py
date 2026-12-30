from pathlib import Path

import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import f1_score, precision_score, recall_score

from energy_forecasting.anomaly_detection.statistical import (
    detect_statistical_anomalies,
)

DATA = Path("data/raw/meter_readings.csv")
REPORT = Path("reports/chronological_anomaly_predictions.csv")

TRAIN_END = "2025-09-30 23:00:00"
TEST_START = "2025-10-01 00:00:00"

CONTAMINATION = 0.002
RANDOM_STATE = 42


def evaluate(name, actual, predicted):
    precision = precision_score(actual, predicted, zero_division=0)
    recall = recall_score(actual, predicted, zero_division=0)
    f1 = f1_score(actual, predicted, zero_division=0)

    tp = (actual & predicted).sum()
    fp = ((~actual) & predicted).sum()
    fn = (actual & (~predicted)).sum()

    print(f"\n{name}")
    print("-" * 45)
    print(f"True positives:  {tp}")
    print(f"False positives: {fp}")
    print(f"False negatives: {fn}")
    print(f"Precision:       {precision:.4f}")
    print(f"Recall:          {recall:.4f}")
    print(f"F1 Score:        {f1:.4f}")


def main():
    df = pd.read_csv(DATA)
    df["timestamp"] = pd.to_datetime(df["timestamp"])

    df = df.sort_values(
        ["timestamp", "equipment_id"]
    ).reset_index(drop=True)

    train = df[df["timestamp"] <= TRAIN_END].copy()
    test = df[df["timestamp"] >= TEST_START].copy()

    if train.empty or test.empty:
        raise ValueError("Training or testing period is empty.")

    print("CHRONOLOGICAL ANOMALY DETECTION")
    print("=" * 55)
    print(f"Training records: {len(train):,}")
    print(f"Testing records:  {len(test):,}")
    print(f"Training period:  {train.timestamp.min()} to {train.timestamp.max()}")
    print(f"Testing period:   {test.timestamp.min()} to {test.timestamp.max()}")
    print(f"Actual test anomalies: {test.anomaly_flag.sum()}")

    # Statistical detector: historical rolling baseline.
    combined = pd.concat([train, test], ignore_index=True)
    statistical_result = detect_statistical_anomalies(combined)

    statistical_test = statistical_result[
        statistical_result["timestamp"] >= TEST_START
    ].copy()

    statistical_test = statistical_test.set_index(
        ["timestamp", "equipment_id"]
    ).sort_index()

    test_indexed = test.set_index(
        ["timestamp", "equipment_id"]
    ).sort_index()

    test_indexed["statistical_anomaly"] = (
        statistical_test["statistical_anomaly"]
    )

    # Isolation Forest: fit exclusively on training data.
    test_indexed["isolation_anomaly"] = False
    test_indexed["isolation_score"] = float("nan")

    feature = ["energy_kwh"]

    for (equipment_id, status), train_group in train.groupby(
        ["equipment_id", "is_operating"]
    ):
        test_mask = (
            (test_indexed.index.get_level_values("equipment_id") == equipment_id)
            & (test_indexed["is_operating"] == status)
        )

        test_group = test_indexed.loc[test_mask]

        if len(train_group) < 10 or test_group.empty:
            continue

        model = IsolationForest(
            n_estimators=200,
            contamination=CONTAMINATION,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )

        model.fit(train_group[feature])

        predictions = model.predict(test_group[feature])
        scores = model.decision_function(test_group[feature])

        test_indexed.loc[
            test_group.index, "isolation_anomaly"
        ] = predictions == -1

        test_indexed.loc[
            test_group.index, "isolation_score"
        ] = scores

    actual = test_indexed["anomaly_flag"].astype(bool)
    statistical = test_indexed["statistical_anomaly"].astype(bool)
    isolation = test_indexed["isolation_anomaly"].astype(bool)

    print("\nTEST-PERIOD MODEL COMPARISON")
    print("=" * 55)

    evaluate("Statistical detector", actual, statistical)
    evaluate("Isolation Forest (training-only)", actual, isolation)

    print("\nOPERATING STATUS BREAKDOWN")
    print("=" * 55)

    for name, prediction in [
        ("Statistical", statistical),
        ("Isolation Forest", isolation),
    ]:
        print(f"\n{name}")
        breakdown = pd.DataFrame({
            "actual": actual,
            "predicted": prediction,
            "tp": actual & prediction,
            "fp": (~actual) & prediction,
            "fn": actual & (~prediction),
        }).groupby(test_indexed["is_operating"]).sum()

        print(breakdown.to_string())

    test_indexed.to_csv(REPORT)
    print(f"\nPredictions saved to: {REPORT}")


if __name__ == "__main__":
    main()

