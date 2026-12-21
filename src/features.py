
import numpy as np
import pandas as pd


# Categorical features
CAT_COLS = [
    "pickup",
    "delivery",
    "lane",
    "equipment",
]

# Numerical features
NUM_COLS = [
    "distance",
    "log_distance",
    "pickup_lat",
    "pickup_lon",
    "delivery_lat",
    "delivery_lon",
    "weight",
    "weight_missing",
    "day_of_week",
    "is_weekend",
    "day_of_month",
    "is_quarter_end_month",
]

FEATURE_COLS = CAT_COLS + NUM_COLS


# Build lookup values using training and validation data
def build_lookups(train_df, val_df):

    # Calculate median weight from training data only
    weight_median = train_df["weight"].abs().median()

    # Combine data to get coordinates for all cities
    data = pd.concat([train_df, val_df], ignore_index=True)

    # Get pickup city coordinates
    pickup_coords = data[
        ["pickup", "pickup_lat", "pickup_lon"]
    ].rename(columns={
        "pickup": "city",
        "pickup_lat": "lat",
        "pickup_lon": "lon"
    })

    # Get delivery city coordinates
    delivery_coords = data[
        ["delivery", "delivery_lat", "delivery_lon"]
    ].rename(columns={
        "delivery": "city",
        "delivery_lat": "lat",
        "delivery_lon": "lon"
    })

    # Combine coordinates and remove missing values
    coords = pd.concat(
        [pickup_coords, delivery_coords]
    ).dropna()

    coords = coords.drop_duplicates("city").set_index("city")

    return {
        "weight_median": weight_median,
        "city_lat": coords["lat"].to_dict(),
        "city_lon": coords["lon"].to_dict()
    }


# Clean data and create features
def create_features(df, lookups):

    df = df.copy()

    # Convert date
    df["date"] = pd.to_datetime(df["date"])

    # Handle missing and negative weights
    df["weight_missing"] = df["weight"].isna().astype(int)

    df["weight"] = df["weight"].abs()

    df["weight"] = df["weight"].fillna(
        lookups["weight_median"]
    )

    # Add city coordinates if they are missing
    for city_type in ["pickup", "delivery"]:

        lat_col = city_type + "_lat"
        lon_col = city_type + "_lon"

        if lat_col not in df.columns:
            df[lat_col] = np.nan

        if lon_col not in df.columns:
            df[lon_col] = np.nan

        df[lat_col] = df[lat_col].fillna(
            df[city_type].map(lookups["city_lat"])
        )

        df[lon_col] = df[lon_col].fillna(
            df[city_type].map(lookups["city_lon"])
        )

    # Create lane feature
    df["lane"] = (
        df["pickup"].astype(str)
        + "_"
        + df["delivery"].astype(str)
    )

    # Distance feature
    df["log_distance"] = np.log1p(df["distance"])

    # Calendar features
    df["day_of_week"] = df["date"].dt.dayofweek

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    df["day_of_month"] = df["date"].dt.day

    df["is_quarter_end_month"] = (
        df["date"].dt.month.isin([3, 6, 9, 12])
    ).astype(int)

    return df


# Remove unusual training labels
def remove_label_outliers(train_df):

    df = train_df.copy()

    # Calculate rate per mile
    df["rate_per_mile"] = (
        df["posted_rate"] / df["distance"].clip(lower=1)
    )

    # Calculate median rate for each lane and equipment type
    lane_median = df.groupby(
        ["pickup", "delivery", "equipment"]
    )["rate_per_mile"].transform("median")

    # Calculate median rate for each equipment type
    equipment_median = df.groupby(
        "equipment"
    )["rate_per_mile"].transform("median")

    # Use lane median when there are at least 3 records
    lane_count = df.groupby(
        ["pickup", "delivery", "equipment"]
    )["posted_rate"].transform("count")

    expected_rate = lane_median.where(
        lane_count >= 3,
        equipment_median
    )

    # Keep records within the expected range
    ratio = df["rate_per_mile"] / expected_rate

    clean_data = df[
        (ratio >= 0.5) & (ratio <= 2.0)
    ].copy()

    print(
        f"Removed {len(df) - len(clean_data)} "
        f"unusual training records."
    )

    return clean_data.drop(columns=["rate_per_mile"])


# Test feature engineering
if __name__ == "__main__":

    train = pd.read_csv("data/train_test.csv")
    val = pd.read_csv("data/validation.csv")
    december = pd.read_csv("data/december_chart_inputs.csv")

    # Build lookups
    lookups = build_lookups(train, val)

    # Test all three datasets
    datasets = [
        ("Train", train),
        ("Validation", val),
        ("December", december)
    ]

    for name, data in datasets:
       
        features = create_features(data, lookups)

        print(f"\n{name}")
        print("Rows:", len(features))

        print("Missing feature values:")
        print(features[FEATURE_COLS].isna().sum())
        print(features[FEATURE_COLS].head(5).to_string())     
    # Check how many training records would be removed
    clean_train = remove_label_outliers(train)
