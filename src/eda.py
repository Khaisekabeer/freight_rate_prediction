import pandas as pd

# 1. Load the datasets
train = pd.read_csv("data/train_test.csv")
val = pd.read_csv("data/validation.csv")
dec = pd.read_csv("data/december_chart_inputs.csv")
print(train.isnull().sum(),val.isnull(),dec.isnull())
# Convert date column to datetime
train["date"] = pd.to_datetime(train["date"])
val["date"] = pd.to_datetime(val["date"])
dec["date"] = pd.to_datetime(dec["date"])

# 2. Basic overview (shape, dates, duplicates, missing values)
print("TRAIN DATA ")
print("Shape:", train.shape)
print("Date range:", train["date"].min().date(), "to", train["date"].max().date())
print("Duplicate load_ids:", train["load_id"].duplicated().sum())
print("Missing values:\n", train.isnull().sum()[train.isnull().sum() > 0])
print("Negative weights:", (train["weight"] <= 0).sum())

print("\n VALIDATION DATA ")
print("Shape:", val.shape)
print("Date range:", val["date"].min().date(), "to", val["date"].max().date())
print("Duplicate load_ids:", val["load_id"].duplicated().sum())
print("Missing values:\n", val.isnull().sum()[val.isnull().sum() > 0])
print("Negative weights:", (val["weight"] <= 0).sum())

print("\nDECEMBER CHART DATA")
print("Shape:", dec.shape)
print("Date range:", dec["date"].min().date(), "to", dec["date"].max().date())
print("Missing columns vs validation:", sorted(set(val.columns) - set(dec.columns)))

# 3. Check if negative weights are just minus-sign typos
normal_weights = train[train["weight"] > 0]["weight"]
neg_weights = train[train["weight"] < 0]["weight"].abs()

print("\nNEGATIVE WEIGHT CHECK ")
print("Median normal weight :", round(normal_weights.median(), 1))
print("Median |neg| weight  :", round(neg_weights.median(), 1))

# 4. Check market_index (does it change much inside a single day?)
within_day_std = train.groupby("date")["market_index"].std().mean()
overall_std = train["market_index"].std()

print("\n MARKET INDEX CHECK ")
print("Within-day std:", round(within_day_std, 4), "| Overall std:", round(overall_std, 4))

# 5. Check rate per mile & corrupted label outliers
train["rate_per_mile"] = train["posted_rate"] / train["distance"]
lane_median = train.groupby(["pickup", "delivery", "equipment"])["rate_per_mile"].transform("median")
ratio = train["rate_per_mile"] / lane_median

print("\n RATE & OUTLIER CHECK")
print("Posted rate min / median / max:", train["posted_rate"].min(), "/", train["posted_rate"].median(), "/", train["posted_rate"].max())
print("Rate/mile min / median / max  :", round(train["rate_per_mile"].min(), 2), "/", round(train["rate_per_mile"].median(), 2), "/", round(train["rate_per_mile"].max(), 2))
print("Too high (> 2x lane median)   :", (ratio > 2.0).sum())
print("Too low  (< 0.5x lane median) :", (ratio < 0.5).sum())

# 6. Check unseen cities and unseen lanes in validation
train_cities = set(train["pickup"]).union(set(train["delivery"]))
val_cities = set(val["pickup"]).union(set(val["delivery"]))

print("\n UNSEEN CITIES & LANES IN VALIDATION ")
print("New cities in validation:", sorted(val_cities - train_cities))

train_lanes = set(zip(train["pickup"], train["delivery"]))
val_lanes = list(zip(val["pickup"], val["delivery"]))
unseen_lane_count = sum(lane not in train_lanes for lane in val_lanes)
print(f"Unseen lane rows: {unseen_lane_count} / {len(val)} ({unseen_lane_count / len(val) * 100:.1f}%)")

# 7. Main price drivers
print("\n MAIN PRICE DRIVERS ")
print("Distance vs posted_rate correlation:", round(train["distance"].corr(train["posted_rate"]), 3))

print("\nMedian rate per mile by equipment:")
print(train.groupby("equipment")["rate_per_mile"].median().round(2))

print("\nMedian rate per mile by day of week (0=Mon .. 6=Sun):")
print(train.groupby(train["date"].dt.dayofweek)["rate_per_mile"].median().round(3))

print("\nMonthly trend:")
train["month"] = train["date"].dt.to_period("M")
monthly = train.groupby("month").agg(
    loads=("posted_rate", "count"),
    median_rpm=("rate_per_mile", "median"),
    mean_market_index=("market_index", "mean"),
)
print(monthly.round(3))
