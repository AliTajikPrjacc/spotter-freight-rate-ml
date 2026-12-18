from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
)
from sklearn.model_selection import KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_PATH = Path(__file__).resolve().parent / "train-test.csv"
DECEMBER_PATH = Path(__file__).resolve().parent / "december-chart-inputs.csv"
LOWER_RPM = 1.0
UPPER_RPM = 4.0
NUMERIC_FEATURES = [
    "distance",
    "log_distance",
    "weight",
    "market_index",
    "quote_signal",
    "month_sin",
    "month_cos",
    "day_of_week_sin",
    "day_of_week_cos",
    "day_of_year_sin",
    "day_of_year_cos",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "latitude_difference",
    "longitude_difference",
]
CATEGORICAL_FEATURES = ["equipment"]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
CITY_SMOOTHING = 20
LANE_SMOOTHING = 100
TARGET_ENCODING_FEATURES = [
    "pickup_log_rate",
    "delivery_log_rate",
    "lane_log_rate",
]


def add_features(data: pd.DataFrame) -> pd.DataFrame:
    result = data.copy()
    result["date"] = pd.to_datetime(result["date"])
    result["weight"] = result["weight"].mask(result["weight"] < 0)
    result["log_distance"] = np.log(result["distance"])

    month_angle = 2 * np.pi * (result["date"].dt.month - 1) / 12
    weekday_angle = 2 * np.pi * result["date"].dt.day_of_week / 7
    year_angle = 2 * np.pi * (result["date"].dt.day_of_year - 1) / 365
    result["month_sin"] = np.sin(month_angle)
    result["month_cos"] = np.cos(month_angle)
    result["day_of_week_sin"] = np.sin(weekday_angle)
    result["day_of_week_cos"] = np.cos(weekday_angle)
    result["day_of_year_sin"] = np.sin(year_angle)
    result["day_of_year_cos"] = np.cos(year_angle)
    result["latitude_difference"] = result["pickup_lat"] - result["delivery_lat"]
    result["longitude_difference"] = result["pickup_lon"] - result["delivery_lon"]
    if "posted_rate" in result.columns:
        result["rate_per_mile"] = result["posted_rate"] / result["distance"]
    return result


def build_city_coordinate_map(data: pd.DataFrame) -> dict[str, tuple[float, float]]:
    city_coordinates = pd.concat(
        [
            pd.DataFrame(
                {
                    "city": data["pickup"],
                    "latitude": data["pickup_lat"],
                    "longitude": data["pickup_lon"],
                }
            ),
            pd.DataFrame(
                {
                    "city": data["delivery"],
                    "latitude": data["delivery_lat"],
                    "longitude": data["delivery_lon"],
                }
            ),
        ],
        ignore_index=True,
    ).dropna(subset=["city", "latitude", "longitude"])
    coordinate_counts = city_coordinates.groupby("city")[
        ["latitude", "longitude"]
    ].nunique()
    conflicting_cities = coordinate_counts.index[
        coordinate_counts.gt(1).any(axis=1)
    ].tolist()
    if conflicting_cities:
        raise ValueError(
            "Cities have inconsistent train coordinates: "
            f"{conflicting_cities}"
        )

    unique_coordinates = city_coordinates.drop_duplicates("city").set_index("city")
    return {
        city: (row["latitude"], row["longitude"])
        for city, row in unique_coordinates.iterrows()
    }


def add_city_coordinates(
    data: pd.DataFrame, coordinate_map: dict[str, tuple[float, float]]
) -> pd.DataFrame:
    result = data.copy()
    for location in ("pickup", "delivery"):
        mapped = result[location].map(coordinate_map)
        if mapped.isna().any():
            unknown_cities = result.loc[mapped.isna(), location].unique().tolist()
            raise ValueError(
                f"No train coordinates found for {location} cities: {unknown_cities}"
            )
        result[f"{location}_lat"] = [coordinates[0] for coordinates in mapped]
        result[f"{location}_lon"] = [coordinates[1] for coordinates in mapped]
    return result


def make_preprocessor(
    scale_numeric: bool, numeric_features: list[str] = NUMERIC_FEATURES
) -> ColumnTransformer:
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))

    return ColumnTransformer(
        transformers=[
            ("numeric", Pipeline(numeric_steps), numeric_features),
            (
                "equipment",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )


def make_target_encodings(
    source: pd.DataFrame,
    source_target: pd.Series,
    destination: pd.DataFrame,
) -> pd.DataFrame:
    global_mean = source_target.mean()
    grouped = pd.DataFrame(
        {
            "pickup": source["pickup"].to_numpy(),
            "delivery": source["delivery"].to_numpy(),
            "target": source_target.to_numpy(),
        }
    )

    pickup_stats = grouped.groupby("pickup")["target"].agg(["sum", "count"])
    pickup_values = (
        pickup_stats["sum"] + CITY_SMOOTHING * global_mean
    ) / (pickup_stats["count"] + CITY_SMOOTHING)
    delivery_stats = grouped.groupby("delivery")["target"].agg(["sum", "count"])
    delivery_values = (
        delivery_stats["sum"] + CITY_SMOOTHING * global_mean
    ) / (delivery_stats["count"] + CITY_SMOOTHING)

    source_pickup = grouped["pickup"].map(pickup_values).fillna(global_mean)
    source_delivery = grouped["delivery"].map(delivery_values).fillna(global_mean)
    grouped["city_prior"] = (source_pickup + source_delivery) / 2
    lane_stats = grouped.groupby(["pickup", "delivery"]).agg(
        target_sum=("target", "sum"),
        target_count=("target", "size"),
        city_prior=("city_prior", "mean"),
    )
    lane_values = (
        lane_stats["target_sum"] + LANE_SMOOTHING * lane_stats["city_prior"]
    ) / (lane_stats["target_count"] + LANE_SMOOTHING)
    lane_values = lane_values.to_dict()

    encoded = pd.DataFrame(index=destination.index)
    encoded["pickup_log_rate"] = (
        destination["pickup"].map(pickup_values).fillna(global_mean)
    )
    encoded["delivery_log_rate"] = (
        destination["delivery"].map(delivery_values).fillna(global_mean)
    )
    city_prior = (
        encoded["pickup_log_rate"] + encoded["delivery_log_rate"]
    ) / 2
    lane_keys = list(zip(destination["pickup"], destination["delivery"]))
    encoded["lane_log_rate"] = (
        pd.Series(lane_keys, index=destination.index)
        .map(lane_values)
        .fillna(city_prior)
    )
    return encoded


def make_oof_target_encodings(
    training_data: pd.DataFrame, training_target: pd.Series
) -> pd.DataFrame:
    encodings = pd.DataFrame(
        index=training_data.index,
        columns=TARGET_ENCODING_FEATURES,
        dtype=float,
    )
    folds = KFold(n_splits=5, shuffle=True, random_state=42)
    for source_positions, destination_positions in folds.split(training_data):
        source = training_data.iloc[source_positions]
        destination = training_data.iloc[destination_positions]
        fold_encodings = make_target_encodings(
            source,
            training_target.iloc[source_positions],
            destination,
        )
        encodings.loc[destination.index, TARGET_ENCODING_FEATURES] = fold_encodings
    return encodings


def report_metrics(
    actual: pd.Series, predicted: np.ndarray, model_name: str, subset_name: str
) -> None:
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    mape = mean_absolute_percentage_error(actual, predicted) * 100
    print(
        f"{model_name} | {subset_name} | rows={len(actual):,} | "
        f"MAE=${mae:,.2f} | RMSE=${rmse:,.2f} | MAPE={mape:.2f}%"
    )


def error_breakdown(
    holdout: pd.DataFrame,
    predictions: np.ndarray,
    inlier_mask: pd.Series,
    group_column: str,
) -> pd.DataFrame:
    errors = holdout.loc[inlier_mask, [group_column, "posted_rate"]].copy()
    errors["predicted_rate"] = predictions[inlier_mask.to_numpy()]
    errors["absolute_error"] = (errors["predicted_rate"] - errors["posted_rate"]).abs()
    errors["signed_error"] = errors["predicted_rate"] - errors["posted_rate"]
    return errors.groupby(group_column, observed=True).agg(
        rows=("absolute_error", "size"),
        mae=("absolute_error", "mean"),
        mean_error=("signed_error", "mean"),
    )


def main() -> None:
    raw_data = pd.read_csv(DATA_PATH)
    data = add_features(raw_data)
    train_mask = data["date"].dt.year.eq(2025) & data["date"].dt.month.between(1, 9)
    october_mask = data["date"].dt.year.eq(2025) & data["date"].dt.month.eq(10)

    training_period = data.loc[train_mask]
    holdout = data.loc[october_mask]
    training_inliers = training_period["rate_per_mile"].between(LOWER_RPM, UPPER_RPM)
    cleaned_training = training_period.loc[training_inliers]
    city_coordinate_map = build_city_coordinate_map(training_period)
    holdout_inliers = holdout["rate_per_mile"].between(LOWER_RPM, UPPER_RPM)

    X_train = cleaned_training[FEATURES]
    y_train = np.log(cleaned_training["posted_rate"])
    X_holdout = holdout[FEATURES]

    models = {
        "Ridge": (
            make_preprocessor(scale_numeric=True),
            Ridge(alpha=10.0),
        ),
        "Random Forest": (
            make_preprocessor(scale_numeric=False),
            RandomForestRegressor(
                n_estimators=200,
                min_samples_leaf=3,
                random_state=42,
                n_jobs=-1,
            ),
        ),
        "HistGradientBoosting": (
            make_preprocessor(scale_numeric=False),
            HistGradientBoostingRegressor(
                max_iter=250,
                learning_rate=0.06,
                l2_regularization=1.0,
                random_state=42,
            ),
        ),
    }

    print(f"Jan-Sep rows before cleaning: {len(training_period):,}")
    print(f"Jan-Sep rows after RPM cleaning: {len(cleaned_training):,}")
    print(
        "Missing training weights for pipeline imputation: "
        f"{cleaned_training['weight'].isna().sum():,}"
    )
    print(f"October holdout rows: {len(holdout):,}")
    print(f"October inlier rows [{LOWER_RPM:g}, {UPPER_RPM:g}] RPM: {holdout_inliers.sum():,}")
    print("\nMetrics after exponentiating log(posted_rate) predictions:")

    base_hgb_predictions = None
    for model_name, (preprocessor, estimator) in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        predicted_rate = np.exp(pipeline.predict(X_holdout))
        if model_name == "HistGradientBoosting":
            base_hgb_predictions = predicted_rate
        report_metrics(
            holdout["posted_rate"],
            predicted_rate,
            model_name,
            "October all rows",
        )
        report_metrics(
            holdout.loc[holdout_inliers, "posted_rate"],
            predicted_rate[holdout_inliers.to_numpy()],
            model_name,
            "October clean rows",
        )

    if base_hgb_predictions is None:
        raise RuntimeError("The baseline HistGradientBoosting model did not run.")

    base_clean_mae = mean_absolute_error(
        holdout.loc[holdout_inliers, "posted_rate"],
        base_hgb_predictions[holdout_inliers.to_numpy()],
    )
    print("\nHistGradientBoosting feature experiments:")

    oof_encodings = make_oof_target_encodings(cleaned_training, y_train)
    holdout_encodings = make_target_encodings(cleaned_training, y_train, holdout)
    encoded_numeric_features = NUMERIC_FEATURES + TARGET_ENCODING_FEATURES
    X_train_encoded = pd.concat([X_train, oof_encodings], axis=1)
    X_holdout_encoded = pd.concat([X_holdout, holdout_encodings], axis=1)
    encoded_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                make_preprocessor(
                    scale_numeric=False,
                    numeric_features=encoded_numeric_features,
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=250,
                    learning_rate=0.06,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )
    encoded_pipeline.fit(X_train_encoded, y_train)
    encoded_predictions = np.exp(encoded_pipeline.predict(X_holdout_encoded))
    report_metrics(
        holdout["posted_rate"],
        encoded_predictions,
        "HGB with smoothed city/lane target encoding",
        "October all rows",
    )
    report_metrics(
        holdout.loc[holdout_inliers, "posted_rate"],
        encoded_predictions[holdout_inliers.to_numpy()],
        "HGB with smoothed city/lane target encoding",
        "October clean rows",
    )
    encoded_clean_mae = mean_absolute_error(
        holdout.loc[holdout_inliers, "posted_rate"],
        encoded_predictions[holdout_inliers.to_numpy()],
    )
    print(
        "City smoothing: "
        f"{CITY_SMOOTHING}; lane smoothing: {LANE_SMOOTHING}."
    )
    training_lanes = set(zip(cleaned_training["pickup"], cleaned_training["delivery"]))
    holdout_lanes = set(zip(holdout["pickup"], holdout["delivery"]))
    unseen_lane_rows = sum(
        lane not in training_lanes
        for lane in zip(holdout["pickup"], holdout["delivery"])
    )
    print(
        f"Unseen October lanes: {len(holdout_lanes - training_lanes):,} distinct; "
        f"{unseen_lane_rows:,} rows use city-mean fallback."
    )
    print(f"Clean-Oct MAE change vs. base HGB: ${encoded_clean_mae - base_clean_mae:+,.2f}")

    ablation_numeric_features = [
        feature
        for feature in NUMERIC_FEATURES
        if feature not in {"market_index", "quote_signal"}
    ]
    ablation_features = ablation_numeric_features + CATEGORICAL_FEATURES
    X_train_ablation = cleaned_training[ablation_features]
    X_holdout_ablation = holdout[ablation_features]
    ablation_pipeline = Pipeline(
        steps=[
            (
                "preprocessor",
                make_preprocessor(
                    scale_numeric=False,
                    numeric_features=ablation_numeric_features,
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=250,
                    learning_rate=0.06,
                    l2_regularization=1.0,
                    random_state=42,
                ),
            ),
        ]
    )
    ablation_pipeline.fit(X_train_ablation, y_train)
    ablation_predictions = np.exp(ablation_pipeline.predict(X_holdout_ablation))
    report_metrics(
        holdout["posted_rate"],
        ablation_predictions,
        "HGB without market_index/quote_signal",
        "October all rows",
    )
    report_metrics(
        holdout.loc[holdout_inliers, "posted_rate"],
        ablation_predictions[holdout_inliers.to_numpy()],
        "HGB without market_index/quote_signal",
        "October clean rows",
    )
    ablation_clean_mae = mean_absolute_error(
        holdout.loc[holdout_inliers, "posted_rate"],
        ablation_predictions[holdout_inliers.to_numpy()],
    )
    print(f"Clean-Oct MAE change vs. base HGB: ${ablation_clean_mae - base_clean_mae:+,.2f}")

    tuning_configs = [
        {
            "learning_rate": 0.06,
            "max_depth": None,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
        },
        {
            "learning_rate": 0.04,
            "max_depth": None,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
        },
        {
            "learning_rate": 0.08,
            "max_depth": None,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
        },
        {
            "learning_rate": 0.06,
            "max_depth": 3,
            "max_leaf_nodes": 15,
            "min_samples_leaf": 20,
        },
        {
            "learning_rate": 0.06,
            "max_depth": 5,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 20,
        },
        {
            "learning_rate": 0.06,
            "max_depth": None,
            "max_leaf_nodes": 31,
            "min_samples_leaf": 50,
        },
        {
            "learning_rate": 0.06,
            "max_depth": None,
            "max_leaf_nodes": 63,
            "min_samples_leaf": 20,
        },
    ]
    tuning_results = []
    best_pipeline = None
    best_predictions = None
    best_config = None
    best_clean_mae = float("inf")
    for config in tuning_configs:
        candidate_pipeline = Pipeline(
            steps=[
                (
                    "preprocessor",
                    make_preprocessor(
                        scale_numeric=False,
                        numeric_features=ablation_numeric_features,
                    ),
                ),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=250,
                        l2_regularization=1.0,
                        random_state=42,
                        **config,
                    ),
                ),
            ]
        )
        candidate_pipeline.fit(X_train_ablation, y_train)
        candidate_predictions = np.exp(
            candidate_pipeline.predict(X_holdout_ablation)
        )
        candidate_clean_mae = mean_absolute_error(
            holdout.loc[holdout_inliers, "posted_rate"],
            candidate_predictions[holdout_inliers.to_numpy()],
        )
        tuning_results.append({**config, "clean_oct_mae": candidate_clean_mae})
        if candidate_clean_mae < best_clean_mae:
            best_pipeline = candidate_pipeline
            best_predictions = candidate_predictions
            best_config = config
            best_clean_mae = candidate_clean_mae

    tuning_table = pd.DataFrame(tuning_results).sort_values("clean_oct_mae")
    tuning_table["max_depth"] = tuning_table["max_depth"].apply(
        lambda depth: "None" if pd.isna(depth) else str(int(depth))
    )
    print("\nSmall HGB tuning sweep (selected by clean-October MAE):")
    print(tuning_table.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    if best_pipeline is None or best_predictions is None or best_config is None:
        raise RuntimeError("The HistGradientBoosting tuning sweep produced no model.")
    print(
        f"Selected parameters: {best_config}; clean-Oct MAE: "
        f"${best_clean_mae:,.2f} on {int(holdout_inliers.sum()):,} rows."
    )
    report_metrics(
        holdout["posted_rate"],
        best_predictions,
        "Tuned HGB",
        "October all rows",
    )
    report_metrics(
        holdout.loc[holdout_inliers, "posted_rate"],
        best_predictions[holdout_inliers.to_numpy()],
        "Tuned HGB",
        "October clean rows",
    )

    clean_holdout = holdout.loc[holdout_inliers].copy()
    clean_holdout["distance_band"] = pd.cut(
        clean_holdout["distance"],
        bins=[0, 500, 1000, 1500, 2000, np.inf],
        labels=["0-500", "500-1000", "1000-1500", "1500-2000", "2000+"],
        include_lowest=True,
    )
    clean_holdout["october_week"] = (
        (clean_holdout["date"].dt.day - 1) // 7 + 1
    )
    clean_predictions = best_predictions[holdout_inliers.to_numpy()]
    print("\nOctober error analysis on in-range rows (error = prediction - actual):")
    for label, grouped_data, column in (
        ("Equipment", holdout, "equipment"),
        ("Distance band (miles)", clean_holdout, "distance_band"),
        ("October week", clean_holdout, "october_week"),
    ):
        grouped_predictions = (
            best_predictions
            if grouped_data is holdout
            else clean_predictions
        )
        summary = error_breakdown(
            grouped_data,
            grouped_predictions,
            holdout_inliers if grouped_data is holdout else pd.Series(
                True, index=grouped_data.index
            ),
            column,
        )
        print(f"\n{label}:")
        print(summary.round(2).to_string())

    december = pd.read_csv(DECEMBER_PATH)
    december = add_city_coordinates(december, city_coordinate_map)
    december = add_features(december)
    december["predicted_rate"] = np.exp(
        best_pipeline.predict(december[ablation_features])
    )
    print("\nDecember chart-input compatibility check:")
    print(f"Mapped Lexington to {city_coordinate_map['Lexington']}")
    print(f"Mapped Fort Wayne to {city_coordinate_map['Fort Wayne']}")
    print(f"Predicted rates for {len(december):,} December rows.")
    print(
        december[["pickup", "delivery", "date", "predicted_rate"]]
        .head()
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
