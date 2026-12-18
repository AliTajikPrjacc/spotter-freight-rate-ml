from pathlib import Path

import pandas as pd


TRAIN_PATH = Path(__file__).resolve().parent / "train-test.csv"
VALIDATION_PATH = Path(__file__).resolve().parent / "validation.csv"


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    validation_df = pd.read_csv(VALIDATION_PATH)
    train_columns = train_df.columns.tolist()
    validation_columns = validation_df.columns.tolist()

    print("Shape:")
    print(train_df.shape)

    print("\nFirst 5 rows:")
    print(train_df.head())

    print("\nColumn types and missing counts:")
    column_summary = train_df.dtypes.rename("dtype").to_frame()
    column_summary["missing_count"] = train_df.isna().sum()
    print(column_summary)

    print("\nSummary statistics for posted_rate and distance:")
    print(train_df[["posted_rate", "distance"]].describe())

    train_df["rate_per_mile"] = train_df["posted_rate"] / train_df["distance"]
    print("\nSummary statistics for rate_per_mile:")
    print(train_df["rate_per_mile"].describe())

    print("\nRate-per-mile outlier counts:")
    print(f"Above 4: {(train_df['rate_per_mile'] > 4).sum():,}")
    print(f"Below 1: {(train_df['rate_per_mile'] < 1).sum():,}")

    print("\nRate-per-mile percentiles:")
    print(train_df["rate_per_mile"].quantile([0.99, 0.999]).rename({0.99: "99%", 0.999: "99.9%"}))

    correlation_columns = [
        "market_index",
        "quote_signal",
        "posted_rate",
        "rate_per_mile",
    ]
    correlations = train_df[correlation_columns].corr()
    print("\nCorrelations with posted_rate and rate_per_mile:")
    print(correlations.loc[["market_index", "quote_signal"], ["posted_rate", "rate_per_mile"]])

    train_df["month"] = pd.to_datetime(train_df["date"]).dt.to_period("M")
    monthly_median_rate = train_df.groupby("month")["rate_per_mile"].median()
    print("\nMonthly median rate-per-mile:")
    print(monthly_median_rate)

    print("\nTrain route counts:")
    print(f"Distinct pickup cities: {train_df['pickup'].nunique()}")
    print(f"Distinct delivery cities: {train_df['delivery'].nunique()}")
    train_lanes = set(zip(train_df["pickup"], train_df["delivery"]))
    validation_lanes = set(zip(validation_df["pickup"], validation_df["delivery"]))
    print(f"Distinct pickup-to-delivery lanes: {len(train_lanes)}")
    unseen_validation_lanes = validation_lanes - train_lanes
    print(f"Validation lanes not seen in train: {len(unseen_validation_lanes)}")
    print(
        "Validation rows on unseen lanes: "
        f"{sum(lane in unseen_validation_lanes for lane in zip(validation_df['pickup'], validation_df['delivery']))}"
    )

    weight_distance_correlations = train_df[["weight", "distance", "posted_rate"]].corr()[
        "posted_rate"
    ].drop("posted_rate")
    print("\nCorrelation of weight and distance with posted_rate:")
    print(weight_distance_correlations)
    print(f"Negative weight rows: {(train_df['weight'] < 0).sum():,}")

    weight_bands = pd.qcut(train_df["weight"], q=4, duplicates="drop")
    median_rate_by_weight = train_df.groupby(weight_bands, observed=True)["rate_per_mile"].median()
    print("\nMedian rate-per-mile by weight quartile:")
    print(median_rate_by_weight)

    print("\nTrain vs validation median distance:")
    print(
        pd.Series(
            {
                "train": train_df["distance"].median(),
                "validation": validation_df["distance"].median(),
            }
        )
    )

    equipment_mix = pd.concat(
        [
            train_df["equipment"].value_counts(normalize=True).mul(100).rename("train_percent"),
            validation_df["equipment"]
            .value_counts(normalize=True)
            .mul(100)
            .rename("validation_percent"),
        ],
        axis=1,
    ).fillna(0)
    print("\nTrain vs validation equipment mix (%):")
    print(equipment_mix)

    common_columns = [column for column in train_columns if column in validation_columns]
    missing_comparison = pd.DataFrame(
        {
            "train_missing": train_df[common_columns].isna().sum(),
            "train_missing_percent": train_df[common_columns].isna().mean().mul(100),
            "validation_missing": validation_df[common_columns].isna().sum(),
            "validation_missing_percent": validation_df[common_columns].isna().mean().mul(100),
        }
    )
    print("\nTrain vs validation missing values in common columns:")
    print(missing_comparison.to_string())
    print("posted_rate is the training target and is absent from validation.")

    train_duplicate_columns = [column for column in train_columns if column != "load_id"]
    validation_duplicate_columns = [
        column for column in validation_columns if column != "load_id"
    ]
    print("\nDuplicate rows excluding load_id:")
    print(
        f"Train: {train_df.duplicated(subset=train_duplicate_columns).sum():,}; "
        f"validation: {validation_df.duplicated(subset=validation_duplicate_columns).sum():,}"
    )

    equipment_order = ["Dry Van", "Reefer", "Flatbed"]
    median_rate_by_equipment = (
        train_df.groupby("equipment")["rate_per_mile"]
        .median()
        .reindex(equipment_order)
    )
    print("\nMedian rate-per-mile by equipment:")
    print(median_rate_by_equipment)

    rate_columns = ["load_id", "equipment", "posted_rate", "distance", "rate_per_mile"]
    print("\n10 highest posted_rate rows:")
    print(
        train_df.nlargest(10, "posted_rate")[rate_columns]
        .to_string(index=False)
    )

    print("\n10 lowest rate_per_mile rows:")
    print(
        train_df.nsmallest(10, "rate_per_mile")[rate_columns]
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
