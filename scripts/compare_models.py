import pandas as pd


def main():
    models = {
        "seasonal_naive": pd.read_csv("reports/seasonal_naive_metrics.csv"),
        "lightgbm": pd.read_csv("reports/lightgbm_metrics.csv"),
        "arima": pd.read_csv("reports/arima_metrics.csv"),
    }

    metrics = ["MAE", "RMSE", "MAPE", "WAPE", "sMAPE"]

    comparison = models["seasonal_naive"][["equipment_id"]].copy()

    for model_name, model_data in models.items():
        columns = ["equipment_id"] + metrics
        comparison = comparison.merge(
            model_data[columns].rename(
                columns={
                    metric: f"{metric}_{model_name}"
                    for metric in metrics
                }
            ),
            on="equipment_id",
            validate="one_to_one",
        )

    for model_name in ["lightgbm", "arima"]:
        for metric in metrics:
            baseline = comparison[f"{metric}_seasonal_naive"]
            model_values = comparison[f"{metric}_{model_name}"]

            comparison[f"{metric}_{model_name}_improvement_pct"] = (
                (baseline - model_values) / baseline * 100
            )

    comparison.to_csv("reports/model_comparison.csv", index=False)

    display_columns = ["equipment_id"]
    for metric in ["MAE", "RMSE", "WAPE"]:
        display_columns.extend(
            [
                f"{metric}_seasonal_naive",
                f"{metric}_lightgbm",
                f"{metric}_arima",
            ]
        )

    print("\nThree-model performance comparison:")
    print(comparison[display_columns].round(3).to_string(index=False))

    print("\nImprovement over Seasonal Naive (%):")
    improvement_columns = ["equipment_id"] + [
        f"{metric}_{model}_improvement_pct"
        for metric in ["MAE", "RMSE", "WAPE"]
        for model in ["lightgbm", "arima"]
    ]
    print(
        comparison[improvement_columns].round(2).to_string(index=False)
    )

    print("\nSaved: reports/model_comparison.csv")


if __name__ == "__main__":
    main()
