"""Train a random forest using random oversampling for late delivery."""

import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder


# Load data and remove exact duplicate delivery records.
db_path = Path(__file__).parent / "data" / "delivery.db"
with sqlite3.connect(db_path) as conn:
    deliveries_df = pd.read_sql_query("SELECT * FROM deliveries", conn)
deliveries_df = deliveries_df.drop_duplicates()

# Parse times and remove records where delivery is timestamped before pickup.
for time_column in [
    "delivery_datetime",
    "pickup_datetime",
    "promised_delivery_datetime",
]:
    deliveries_df[time_column] = pd.to_datetime(deliveries_df[time_column])
deliveries_df = deliveries_df.loc[
    deliveries_df["delivery_datetime"] >= deliveries_df["pickup_datetime"]
].copy()

# Create the binary target: 1 = late, 0 = on time.
deliveries_df["late_delivery"] = (
    deliveries_df["delivery_datetime"]
    > deliveries_df["promised_delivery_datetime"]
).astype(int)

# Convert numeric fields and remove invalid negative parcel weights.
deliveries_df["parcel_weight_kg"] = pd.to_numeric(
    deliveries_df["parcel_weight_kg"], errors="coerce"
)
deliveries_df = deliveries_df.loc[
    deliveries_df["parcel_weight_kg"].isna()
    | (deliveries_df["parcel_weight_kg"] >= 0)
].copy()
deliveries_df["driver_experience_months"] = pd.to_numeric(
    deliveries_df["driver_experience_months"], errors="coerce"
)

# Preserve missing route-stop values as an explicit categorical value.
deliveries_df["num_stops_on_route"] = pd.to_numeric(
    deliveries_df["num_stops_on_route"], errors="coerce"
).astype("Int64").astype("string").fillna("Unknown")

numeric_columns = [
    "distance_km",
    "parcel_weight_kg",
    "driver_experience_months",
]
categorical_columns = [
    "branch",
    "delivery_priority",
    "driver_id",
    "vehicle_type",
    "parcel_category",
    "num_stops_on_route",
]
model_columns = numeric_columns + categorical_columns + ["late_delivery"]

# Drop rows missing required predictors, except driver experience, which is
# filled from that driver's training records after the split.
required_columns = [
    "distance_km",
    "parcel_weight_kg",
    "branch",
    "delivery_priority",
    "driver_id",
    "vehicle_type",
    "parcel_category",
    "num_stops_on_route",
    "late_delivery",
]
model_df = deliveries_df[model_columns].dropna(subset=required_columns).copy()
X = model_df[numeric_columns + categorical_columns]
y = model_df["late_delivery"]

# Use a stratified 80/10/10 split.
X_train, X_holdout, y_train, y_holdout = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_validation, X_test, y_validation, y_test = train_test_split(
    X_holdout, y_holdout, test_size=0.50, random_state=42, stratify=y_holdout
)

# Fill driver experience from training records for the same driver only.
experience_by_driver = X_train.groupby("driver_id")[
    "driver_experience_months"
].median()
for split_features in (X_train, X_validation, X_test):
    split_features.loc[:, "driver_experience_months"] = (
        split_features["driver_experience_months"]
        .fillna(split_features["driver_id"].map(experience_by_driver))
    )

# Random forests do not need numeric scaling. Keep numbers numeric and one-hot
# encode categories after oversampling; oversampling sees original row values.
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", "passthrough", numeric_columns),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            categorical_columns,
        ),
    ]
)

forest_settings = {
    "n_estimators": 200,
    "max_depth": None,
    "min_samples_leaf": 25,
    "class_weight": None,
    "random_state": 42,
    "n_jobs": -1,
}
thresholds = [0.5, 0.45, 0.4, 0.3, 0.2, 0.1]

# The sampler is inside the imbalanced-learn pipeline, so it resamples only
# training data; validation and test data keep their original class balance.
candidate = Pipeline(
    steps=[
        ("resample", RandomOverSampler(random_state=42)),
        ("encode", preprocessor),
        ("classifier", RandomForestClassifier(**forest_settings)),
    ]
)
candidate.fit(X_train, y_train)
validation_probabilities = candidate.predict_proba(X_validation)[:, 1]

# Choose a probability threshold using validation F2, which favors recall.
validation_results = []
for threshold in thresholds:
    validation_predictions = (validation_probabilities >= threshold).astype(int)
    validation_results.append(
        {
            "threshold": threshold,
            "recall": recall_score(
                y_validation, validation_predictions, zero_division=0
            ),
            "precision": precision_score(
                y_validation, validation_predictions, zero_division=0
            ),
            "f2": fbeta_score(
                y_validation, validation_predictions, beta=2, zero_division=0
            ),
        }
    )

validation_results_df = pd.DataFrame(validation_results).sort_values(
    "f2", ascending=False
)
print("Random oversampling validation results, ranked by F2:")
print(validation_results_df.to_string(index=False, float_format="{:.3f}"))
best = validation_results_df.iloc[0]
best_threshold = float(best["threshold"])
print(
    f"Selected threshold: {best_threshold:.2f}, "
    f"recall={best['recall']:.3f}, precision={best['precision']:.3f}, "
    f"F2={best['f2']:.3f}"
)

# Refit on training plus validation, then evaluate on the untouched test set.
X_train_validation = pd.concat([X_train, X_validation])
y_train_validation = pd.concat([y_train, y_validation])
model = Pipeline(
    steps=[
        ("resample", RandomOverSampler(random_state=42)),
        ("encode", preprocessor),
        ("classifier", RandomForestClassifier(**forest_settings)),
    ]
)
model.fit(X_train_validation, y_train_validation)

test_probabilities = model.predict_proba(X_test)[:, 1]
y_pred = (test_probabilities >= best_threshold).astype(int)
print(f"Test threshold:  {best_threshold:.2f}")
print(f"Test accuracy:   {accuracy_score(y_test, y_pred):.6f}")
print(f"Test precision:  {precision_score(y_test, y_pred, zero_division=0):.6f}")
print(f"Test recall:     {recall_score(y_test, y_pred, zero_division=0):.6f}")
print(f"Test F1 score:   {f1_score(y_test, y_pred, zero_division=0):.6f}")
print(f"Test ROC AUC:    {roc_auc_score(y_test, test_probabilities):.6f}")

matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
print("Confusion matrix (rows=actual, columns=predicted; 0=on time, 1=late):")
print(matrix)

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay(
    confusion_matrix=matrix, display_labels=["On time", "Late"]
).plot(ax=axes[0], colorbar=False)
RocCurveDisplay.from_predictions(y_test, test_probabilities, ax=axes[1])
fig.tight_layout()
plt.show()
