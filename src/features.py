
import numpy as np
import pandas as pd


CAT_COLS = [
    "pickup",
    "delivery",
    "lane",
    "equipment",
]

# market_index and quote_signal are left out on purpose: the December
# chart inputs don't have them, and adding them made validation worse.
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


# Values learned once and reused for every dataset, so train,
# validation and December rows are filled in the same way.
def build_lookups(train_df, val_df):

    # Median weight comes from training data only, to avoid leakage
    weight_median = train_df["weight"].abs().median()

    # City coordinates are just map positions (not labels), so it's safe
    # to collect them from both datasets. This covers cities that only
    # appear in validation.
    data = pd.concat([train_df, val_df], ignore_index=True)

    pickup_coords = data[
        ["pickup", "pickup_lat", "pickup_lon"]
    ].rename(columns={
        "pickup": "city",
        "pickup_lat": "lat",
        "pickup_lon": "lon"
    })

    delivery_coords = data[
        ["delivery", "delivery_lat", "delivery_lon"]
    ].rename(columns={
        "delivery": "city",
        "delivery_lat": "lat",
        "delivery_lon": "lon"
    })

    coords = pd.concat(
        [pickup_coords, delivery_coords]
    ).dropna()

    coords = coords.drop_duplicates("city").set_index("city")

    return {
        "weight_median": weight_median,
        "city_lat": coords["lat"].to_dict(),
        "city_lon": coords["lon"].to_dict()
    }


def create_features(df, lookups):

    df = df.copy()

    df["date"] = pd.to_datetime(df["date"])

    # Negative weights look like minus-sign typos (their size matches
    # normal weights), so we keep the number and drop the sign.
    # Missing weights get the median, plus a flag so the model knows.
    df["weight_missing"] = df["weight"].isna().astype(int)

    df["weight"] = df["weight"].abs()

    df["weight"] = df["weight"].fillna(
        lookups["weight_median"]
    )

    # The December file has no coordinate columns at all,
    # so create them and fill from the city lookup.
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

    df["lane"] = (
        df["pickup"].astype(str)
        + "_"
        + df["delivery"].astype(str)
    )

    df["log_distance"] = np.log1p(df["distance"])

    # Calendar features. The effect is small: weekend loads are about
    # 2% cheaper per mile than midweek ones in the training data.
    df["day_of_week"] = df["date"].dt.dayofweek

    df["is_weekend"] = (
        df["day_of_week"] >= 5
    ).astype(int)

    df["day_of_month"] = df["date"].dt.day

    df["is_quarter_end_month"] = (
        df["date"].dt.month.isin([3, 6, 9, 12])
    ).astype(int)

    return df


# Drops training rows whose rate per mile is far from normal for their lane.
# These look like data-entry errors and would pull the model off course.
def remove_label_outliers(train_df):

    df = train_df.copy()

    df["rate_per_mile"] = (
        df["posted_rate"] / df["distance"].clip(lower=1)
    )

    lane_median = df.groupby(
        ["pickup", "delivery", "equipment"]
    )["rate_per_mile"].transform("median")

    equipment_median = df.groupby(
        "equipment"
    )["rate_per_mile"].transform("median")

    # A lane median from 1-2 loads isn't reliable,
    # so small lanes are compared with their equipment median instead.
    lane_count = df.groupby(
        ["pickup", "delivery", "equipment"]
    )["posted_rate"].transform("count")

    expected_rate = lane_median.where(
        lane_count >= 3,
        equipment_median
    )

    # Keep rows between half and double the expected rate
    ratio = df["rate_per_mile"] / expected_rate

    clean_data = df[
        (ratio >= 0.5) & (ratio <= 2.0)
    ].copy()

    print(
        f"Removed {len(df) - len(clean_data)} "
        f"unusual training records."
    )

    return clean_data.drop(columns=["rate_per_mile"])


# Quick check: run this file directly to see the features
# for all three datasets and spot any missing values.
if __name__ == "__main__":

    train = pd.read_csv("data/train_test.csv")
    val = pd.read_csv("data/validation.csv")
    december = pd.read_csv("data/december_chart_inputs.csv")

    lookups = build_lookups(train, val)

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

    clean_train = remove_label_outliers(train)
