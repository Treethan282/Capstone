"""Train and evaluate a logistic regression model for late deliveries."""

import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    RocCurveDisplay,
)
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Open the SQLite database and load delivery records.
db_path = Path(__file__).parent / "data" / "delivery.db"
with sqlite3.connect(db_path) as conn:
    deliveries_df = pd.read_sql_query("SELECT * FROM deliveries", conn)

# Remove only exact duplicate delivery records, before selecting model columns.
deliveries_df = deliveries_df.drop_duplicates()

# Build the target: 1 means late, 0 means on time.
deliveries_df["delivery_datetime"] = pd.to_datetime(
    deliveries_df["delivery_datetime"]
)
deliveries_df["pickup_datetime"] = pd.to_datetime(
    deliveries_df["pickup_datetime"]
)
deliveries_df["promised_delivery_datetime"] = pd.to_datetime(
    deliveries_df["promised_delivery_datetime"]
)

# Exclude records where delivery is timestamped before pickup.
deliveries_df = deliveries_df.loc[
    deliveries_df["delivery_datetime"] >= deliveries_df["pickup_datetime"]
].copy()

deliveries_df["late_delivery"] = (
    deliveries_df["delivery_datetime"]
    > deliveries_df["promised_delivery_datetime"]
).astype(int)

# Convert parcel weight values from strings to numbers.
deliveries_df["parcel_weight_kg"] = pd.to_numeric(
    deliveries_df["parcel_weight_kg"], errors="coerce"
)
# Remove records with impossible negative parcel weights; preserve missing weights
# so the existing complete-case filter handles them separately.
deliveries_df = deliveries_df[
    deliveries_df["parcel_weight_kg"].isna()
    | (deliveries_df["parcel_weight_kg"] >= 0)
].copy()
deliveries_df["num_stops_on_route"] = pd.to_numeric(
    deliveries_df["num_stops_on_route"], errors="coerce"
).astype("Int64").astype("string").fillna("Unknown")
deliveries_df["driver_experience_months"] = pd.to_numeric(
    deliveries_df["driver_experience_months"], errors="coerce"
)
# Keep predictors and target; rows with unknown stop counts are retained as a category.
model_df = deliveries_df[
    [
        "distance_km",
        "parcel_weight_kg",
        "num_stops_on_route",
        "driver_experience_months",
        "branch",
        "delivery_priority",
        "driver_id",
        "vehicle_type",
        "parcel_category",
        "late_delivery",
    ]
].dropna(
    subset=[
        "distance_km",
        "parcel_weight_kg",
        "num_stops_on_route",
        "branch",
        "delivery_priority",
        "driver_id",
        "vehicle_type",
        "parcel_category",
        "late_delivery",
    ]
).copy()

# Set up model inputs and target.
X = model_df[
    [
        "distance_km",
        "parcel_weight_kg",
        "num_stops_on_route",
        "driver_experience_months",
        "branch",
        "delivery_priority",
        "driver_id",
        "vehicle_type",
        "parcel_category",
    ]
]
y = model_df["late_delivery"]

# Split 80% for training and 20% for holdout; split holdout evenly into 10%/10%.
X_train, X_holdout, y_train, y_holdout = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)
X_validation, X_test, y_validation, y_test = train_test_split(
    X_holdout, y_holdout, test_size=0.50, random_state=42, stratify=y_holdout
)

# Fill missing experience from the same driver's training records only.
experience_by_driver = X_train.groupby("driver_id")[
    "driver_experience_months"
].median()
for split_features in (X_train, X_validation, X_test):
    split_features.loc[:, "driver_experience_months"] = (
        split_features["driver_experience_months"]
        .fillna(split_features["driver_id"].map(experience_by_driver))
    )

# Scale numeric predictors and one-hot encode categorical predictors.
preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            StandardScaler(),
            [
                "distance_km",
                "parcel_weight_kg",
                "driver_experience_months",
            ],
        ),
        (
            "categorical",
            OneHotEncoder(handle_unknown="ignore"),
            [
                "branch",
                "delivery_priority",
                "driver_id",
                "vehicle_type",
                "parcel_category",
                "num_stops_on_route",
            ],
        ),
    ]
)
model = make_pipeline(preprocessor, LogisticRegression(random_state=42))
model.fit(X_train, y_train)

# Compare validation recall and precision at several probability thresholds.
validation_probabilities = model.predict_proba(X_validation)[:, 1]
print("Validation metrics by probability threshold:")
for threshold in [0.5, 0.4, 0.3, 0.2, 0.1]:
    validation_predictions = (validation_probabilities >= threshold).astype(int)
    print(
        f"Threshold {threshold:.1f}: "
        f"recall={recall_score(y_validation, validation_predictions, zero_division=0):.3f}, "
        f"precision={precision_score(y_validation, validation_predictions, zero_division=0):.3f}"
    )

print(f"Rows used after exact duplicates and missing model values: {len(model_df)}")
print(
    "Split sizes: "
    f"train={len(X_train)} ({len(X_train) / len(X):.0%}), "
    f"validation={len(X_validation)} ({len(X_validation) / len(X):.0%}), "
    f"test={len(X_test)} ({len(X_test) / len(X):.0%})"
)

# Evaluate once on the held-out test set using the default threshold.
y_pred = model.predict(X_test)
y_probability = model.predict_proba(X_test)[:, 1]
print(f"Test accuracy:  {accuracy_score(y_test, y_pred):.6f}")
print(f"Test precision: {precision_score(y_test, y_pred, zero_division=0):.6f}")
print(f"Test recall:    {recall_score(y_test, y_pred, zero_division=0):.6f}")
print(f"Test F1 score:  {f1_score(y_test, y_pred, zero_division=0):.6f}")
print(f"Test ROC AUC:   {roc_auc_score(y_test, y_probability):.6f}")

matrix = confusion_matrix(y_test, y_pred, labels=[0, 1])
print("Confusion matrix (rows=actual, columns=predicted; 0=on time, 1=late):")
print(matrix)

# Plot the confusion matrix and ROC curve.
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay(
    confusion_matrix=matrix, display_labels=["On time", "Late"]
).plot(ax=axes[0], colorbar=False)
RocCurveDisplay.from_predictions(y_test, y_probability, ax=axes[1])
fig.tight_layout()
plt.show()
 
