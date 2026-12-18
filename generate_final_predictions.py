from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.pipeline import Pipeline

from model_comparison import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DECEMBER_PATH,
    LOWER_RPM,
    NUMERIC_FEATURES,
    UPPER_RPM,
    add_city_coordinates,
    add_features,
    build_city_coordinate_map,
    make_preprocessor,
)


ROOT = Path(__file__).resolve().parent
VALIDATION_PATH = ROOT / "validation.csv"
TEMPLATE_PATH = ROOT / "validation-predictions-template.csv"
PREDICTIONS_PATH = ROOT / "validation_predictions.csv"
OUTPUT_COLUMNS = ["load_id", "predicted_rate"]
NUMERIC_MODEL_FEATURES = [
    feature
    for feature in NUMERIC_FEATURES
    if feature not in {"market_index", "quote_signal"}
]
MODEL_FEATURES = NUMERIC_MODEL_FEATURES + CATEGORICAL_FEATURES


def validate_positive_predictions(rates: np.ndarray, distances: pd.Series, label: str) -> None:
    if not np.isfinite(rates).all() or (rates <= 0).any():
        raise ValueError(f"{label} predictions must all be finite and positive.")

    rate_per_mile = rates / distances.to_numpy()
    median_rate_per_mile = float(np.median(rate_per_mile))
    if not 1.5 <= median_rate_per_mile <= 3.0:
        raise ValueError(
            f"{label} median rate-per-mile looks unreasonable: "
            f"{median_rate_per_mile:.3f}"
        )
    if rate_per_mile.max() >= 10:
        raise ValueError(
            f"{label} contains an absurd rate-per-mile: {rate_per_mile.max():.3f}"
        )

    print(
        f"{label} rate-per-mile: median={median_rate_per_mile:.3f}, "
        f"min={rate_per_mile.min():.3f}, "
        f"99th percentile={np.quantile(rate_per_mile, 0.99):.3f}, "
        f"max={rate_per_mile.max():.3f}"
    )


def main() -> None:
    raw_training = pd.read_csv(DATA_PATH)
    training = add_features(raw_training)
    training_mask = (
        training["date"].dt.year.eq(2025)
        & training["date"].dt.month.between(1, 10)
    )
    training_period = training.loc[training_mask]
    training_inliers = training_period["rate_per_mile"].between(LOWER_RPM, UPPER_RPM)
    cleaned_training = training_period.loc[training_inliers]
    city_coordinates = build_city_coordinate_map(training_period)

    numeric_features = NUMERIC_MODEL_FEATURES
    X_train = cleaned_training[MODEL_FEATURES]
    y_train = np.log(cleaned_training["posted_rate"])
    model = Pipeline(
        steps=[
            (
                "preprocessor",
                make_preprocessor(
                    scale_numeric=False,
                    numeric_features=numeric_features,
                ),
            ),
            (
                "model",
                HistGradientBoostingRegressor(
                    max_iter=250,
                    learning_rate=0.04,
                    l2_regularization=1.0,
                    max_depth=None,
                    max_leaf_nodes=31,
                    min_samples_leaf=20,
                    random_state=42,
                ),
            ),
        ]
    )
    model.fit(X_train, y_train)
    print(
        f"Fitted tuned HGB on {len(cleaned_training):,} cleaned Jan-Oct rows "
        f"({len(training_period) - len(cleaned_training):,} RPM outliers removed)."
    )

    template = pd.read_csv(TEMPLATE_PATH, dtype={"load_id": "string"})
    validation = pd.read_csv(VALIDATION_PATH, dtype={"load_id": "string"})
    if template["load_id"].duplicated().any() or validation["load_id"].duplicated().any():
        raise ValueError("Template and validation load_id values must be unique.")
    if set(template["load_id"]) != set(validation["load_id"]):
        raise ValueError("Template IDs do not match validation IDs.")
    validation_by_id = validation.set_index("load_id", drop=False)
    validation_ordered = validation_by_id.loc[template["load_id"]].reset_index(drop=True)

    validation_features = add_features(validation_ordered)
    validation_rates = np.exp(model.predict(validation_features[MODEL_FEATURES]))
    validate_positive_predictions(validation_rates, validation_features["distance"], "Validation")
    predictions = pd.DataFrame(
        {
            "load_id": template["load_id"],
            "predicted_rate": validation_rates,
        },
        columns=OUTPUT_COLUMNS,
    )
    if len(predictions) != 12_000 or not predictions["load_id"].equals(template["load_id"]):
        raise ValueError("Prediction rows or IDs do not match the template order.")
    predictions.to_csv(PREDICTIONS_PATH, index=False)
    print(f"Saved {len(predictions):,} validation predictions to {PREDICTIONS_PATH.name}.")

    december_original = pd.read_csv(DECEMBER_PATH)
    if not {"Lexington", "Fort Wayne"}.issubset(city_coordinates):
        raise ValueError("Training coordinates are missing Lexington or Fort Wayne.")
    december = add_city_coordinates(december_original, city_coordinates)
    december_features = add_features(december)
    december_rates = np.exp(model.predict(december_features[MODEL_FEATURES]))
    validate_positive_predictions(december_rates, december_features["distance"], "December")

    if list(december_original.columns) != [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]:
        raise ValueError("December input columns or order differ from the expected template.")
    december_output = december_original.copy()
    december_output["predicted_rate"] = december_rates
    for column in december_original.columns:
        if column != "predicted_rate" and not december_output[column].equals(
            december_original[column]
        ):
            raise ValueError(f"Unexpected change to December input column {column}.")
    december_output.to_csv(DECEMBER_PATH, index=False)

    december_saved = pd.read_csv(DECEMBER_PATH)
    if list(december_saved.columns) != list(december_original.columns):
        raise ValueError("December output changed the input columns.")
    for column in december_original.columns:
        if column != "predicted_rate" and not december_saved[column].equals(
            december_original[column]
        ):
            raise ValueError(f"December input column {column} changed when saved.")
    print(
        f"Filled predicted_rate for {len(december_saved)} December rows; "
        "all other columns are unchanged."
    )


if __name__ == "__main__":
    main()
