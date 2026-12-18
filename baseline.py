from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)


DATA_PATH = Path(__file__).resolve().parent / "train-test.csv"
LOWER_RPM = 1.0
UPPER_RPM = 4.0


def report_metrics(actual: pd.Series, predicted: pd.Series, label: str) -> None:
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = mean_absolute_percentage_error(actual, predicted) * 100
    print(f"\n{label} ({len(actual):,} rows):")
    print(f"MAE:  ${mae:,.2f}")
    print(f"RMSE: ${rmse:,.2f}")
    print(f"MAPE: {mape:.2f}%")


def main() -> None:
    data = pd.read_csv(DATA_PATH)
    data["date"] = pd.to_datetime(data["date"])
    data["rate_per_mile"] = data["posted_rate"] / data["distance"]

    training_period = data.loc[
        data["date"].between("2025-01-01", "2025-09-30")
    ].copy()
    holdout = data.loc[
        data["date"].between("2025-10-01", "2025-10-31")
    ].copy()

    negative_weight_count = training_period["weight"].lt(0).sum()
    training_period.loc[training_period["weight"].lt(0), "weight"] = np.nan
    inlier_training = training_period["rate_per_mile"].between(LOWER_RPM, UPPER_RPM)
    cleaned_training = training_period.loc[inlier_training]
    equipment_medians = cleaned_training.groupby("equipment")["rate_per_mile"].median()

    print(f"Jan-Sep training rows before cleaning: {len(training_period):,}")
    print(f"Training rows dropped outside [{LOWER_RPM:g}, {UPPER_RPM:g}] RPM: {(~inlier_training).sum():,}")
    print(f"Negative training weights set to NaN: {negative_weight_count:,}")
    print(f"Cleaned training rows: {len(cleaned_training):,}")
    print("\nMedian rate-per-mile by equipment:")
    print(equipment_medians)

    holdout["predicted_rate"] = (
        holdout["equipment"].map(equipment_medians) * holdout["distance"]
    )
    if holdout["predicted_rate"].isna().any():
        missing_equipment = holdout.loc[
            holdout["predicted_rate"].isna(), "equipment"
        ].unique()
        raise ValueError(
            "No training median rate-per-mile for holdout equipment: "
            f"{missing_equipment.tolist()}"
        )

    report_metrics(holdout["posted_rate"], holdout["predicted_rate"], "October holdout, all rows")

    holdout_inliers = holdout["rate_per_mile"].between(LOWER_RPM, UPPER_RPM)
    print(
        f"\nOctober outlier rows outside [{LOWER_RPM:g}, {UPPER_RPM:g}] RPM: "
        f"{(~holdout_inliers).sum():,}"
    )
    report_metrics(
        holdout.loc[holdout_inliers, "posted_rate"],
        holdout.loc[holdout_inliers, "predicted_rate"],
        "October holdout, excluding outliers",
    )


if __name__ == "__main__":
    main()
