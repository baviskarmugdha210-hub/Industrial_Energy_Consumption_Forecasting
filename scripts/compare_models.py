import pandas as pd

seasonal = pd.read_csv("reports/seasonal_naive_metrics.csv")
lightgbm = pd.read_csv("reports/lightgbm_metrics.csv")

comparison = seasonal.merge(
    lightgbm,
    on="equipment_id",
    suffixes=("_seasonal", "_lightgbm"),
)

metrics = ["MAE", "RMSE", "MAPE", "WAPE", "sMAPE"]

for metric in metrics:
    comparison[f"{metric}_improvement_pct"] = (
        (
            comparison[f"{metric}_seasonal"]
            - comparison[f"{metric}_lightgbm"]
        )
        / comparison[f"{metric}_seasonal"]
        * 100
    )

comparison.to_csv("reports/model_comparison.csv", index=False)

print(comparison[
    ["equipment_id"]
    + [f"{metric}_improvement_pct" for metric in metrics]
].round(2).to_string(index=False))

print("\nSaved: reports/model_comparison.csv")
