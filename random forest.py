"""Train and evaluate a random forest model for late deliveries."""

import sqlite3
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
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
# Tune class weighting, tree depth, leaf size, and threshold on validation data.
# F2 weights recall more heavily than precision.
validation_results = []
thresholds = [0.5, 0.45, 0.4, 0.3, 0.2, 0.1]

for class_weight in [None, "balanced"]:
    for max_depth in [4, 8, 12, None]:
        for min_samples_leaf in [1, 10, 25]:
            candidate = make_pipeline(
                preprocessor,
                RandomForestClassifier(
                    n_estimators=200,
                    max_depth=max_depth,
                    min_samples_leaf=min_samples_leaf,
                    class_weight=class_weight,
                    random_state=42,
                    n_jobs=-1,
                ),
            )
            candidate.fit(X_train, y_train)
            probabilities = candidate.predict_proba(X_validation)[:, 1]

            for threshold in thresholds:
                predictions = (probabilities >= threshold).astype(int)
                validation_results.append(
                    {
                        "class_weight": "None" if class_weight is None else class_weight,
                        "max_depth": max_depth,
                        "min_samples_leaf": min_samples_leaf,
                        "threshold": threshold,
                        "recall": recall_score(
                            y_validation, predictions, zero_division=0
                        ),
                        "precision": precision_score(
                            y_validation, predictions, zero_division=0
                        ),
                        "f2": fbeta_score(
                            y_validation, predictions, beta=2, zero_division=0
                        ),
                    }
                )

validation_results_df = pd.DataFrame(validation_results).sort_values(
    "f2", ascending=False
)
print("Top validation configurations, ranked by F2:")
print(validation_results_df.head(10).to_string(index=False, float_format="{:.3f}"))
print("Best validation result for each class_weight:")
print(
    validation_results_df.groupby("class_weight", dropna=False)
    .head(1)
    .to_string(index=False, float_format="{:.3f}")
)

best = validation_results_df.iloc[0]
best_class_weight = None if best["class_weight"] == "None" else best["class_weight"]
best_depth = None if pd.isna(best["max_depth"]) else int(best["max_depth"])
best_leaf_size = int(best["min_samples_leaf"])
best_threshold = float(best["threshold"])
print(
    "Selected on validation: "
    f"class_weight={best['class_weight']}, max_depth={best_depth}, "
    f"min_samples_leaf={best_leaf_size}, "
    f"threshold={best_threshold:.2f}, recall={best['recall']:.3f}, "
    f"precision={best['precision']:.3f}, F2={best['f2']:.3f}"
)

print(f"Rows used after exact duplicates and missing model values: {len(model_df)}")
print(
    "Split sizes: "
    f"train={len(X_train)} ({len(X_train) / len(X):.0%}), "
    f"validation={len(X_validation)} ({len(X_validation) / len(X):.0%}), "
    f"test={len(X_test)} ({len(X_test) / len(X):.0%})"
)

# Refit selected forest on train plus validation data; evaluate test only once.
X_train_validation = pd.concat([X_train, X_validation])
y_train_validation = pd.concat([y_train, y_validation])
model = make_pipeline(
    preprocessor,
    RandomForestClassifier(
        n_estimators=200,
        max_depth=best_depth,
        min_samples_leaf=best_leaf_size,
        class_weight=best_class_weight,
        random_state=42,
        n_jobs=-1,
    ),
)
model.fit(X_train_validation, y_train_validation)

y_probability = model.predict_proba(X_test)[:, 1]
y_pred = (y_probability >= best_threshold).astype(int)
print(f"Test threshold:  {best_threshold:.2f}")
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
 
