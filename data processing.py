"""Load delivery records and create the late-delivery target."""

import sqlite3
from pathlib import Path

import pandas as pd


DEFAULT_DB = Path(__file__).parent / "data" / "delivery.db"


def load_and_process_deliveries(db_path: Path = DEFAULT_DB) -> pd.DataFrame:
    """Return deduplicated delivery features and the late-delivery target."""
    with sqlite3.connect(db_path) as conn:
        deliveries_df = pd.read_sql_query("SELECT * FROM deliveries", conn)

    # Remove exact duplicate delivery records before building the model data.
    deliveries_df = deliveries_df.drop_duplicates().copy()

    # Parse timestamps before comparing them. The database columns are named
    # delivery_datetime and promised_delivery_datetime.
    deliveries_df["delivery_datetime"] = pd.to_datetime(
        deliveries_df["delivery_datetime"]
    )
    deliveries_df["promised_delivery_datetime"] = pd.to_datetime(
        deliveries_df["promised_delivery_datetime"]
    )

    deliveries_df["late_delivery"] = (
        deliveries_df["delivery_datetime"]
        > deliveries_df["promised_delivery_datetime"]
    ).astype(int)

    # Convert parcel weight strings to numeric values.
    deliveries_df["parcel_weight_kg"] = pd.to_numeric(
        deliveries_df["parcel_weight_kg"], errors="coerce"
    )

    # Remove records with negative weights, but leave missing weights as NaN.
    deliveries_df = deliveries_df[
        deliveries_df["parcel_weight_kg"].isna()
        | (deliveries_df["parcel_weight_kg"] >= 0)
    ].copy()

    # The database stores driver experience as text; convert it to numeric.
    # Unparseable values become missing values (NaN).
    deliveries_df["driver_experience_months"] = pd.to_numeric(
        deliveries_df["driver_experience_months"], errors="coerce"
    )

    # Build a lookup table containing each driver's median known experience.
    # Using the median handles cases where one driver has slightly different
    # experience values recorded across multiple delivery rows.
    experience_by_driver = deliveries_df.groupby("driver_id")[
        "driver_experience_months"
    ].median()

    # Fill a missing experience value from another row with the same driver ID.
    # If a driver has no known experience anywhere, the value remains missing.
    deliveries_df["driver_experience_months"] = deliveries_df[
        "driver_experience_months"
    ].fillna(deliveries_df["driver_id"].map(experience_by_driver))

    # Convert route-stop counts to nullable integers, then strings for encoding.
    # This treats counts as categories in the model rather than numeric magnitudes.
    deliveries_df["num_stops_on_route"] = pd.to_numeric(
        deliveries_df["num_stops_on_route"], errors="coerce"
    ).astype("Int64").astype("string")

    # Preserve rows with missing stop counts by assigning a separate category.
    # OneHotEncoder can then create an indicator column for "Unknown".
    deliveries_df["num_stops_on_route"] = deliveries_df[
        "num_stops_on_route"
    ].fillna("Unknown")

    # Keep the fields needed to inspect driver matching and model inputs.
    return deliveries_df[
        [
            "distance_km",
            "parcel_weight_kg",
            "driver_id",
            "driver_experience_months",
            "num_stops_on_route",
            "late_delivery",
        ]
    ].copy()


if __name__ == "__main__":
    deliveries_df = load_and_process_deliveries()
    print(deliveries_df.head())
    print("\nLate-delivery counts:")
    print(deliveries_df["late_delivery"].value_counts())

print(deliveries_df.head())

print(deliveries_df["late_delivery"].mean())



#adding deliveries parcel weight into model




