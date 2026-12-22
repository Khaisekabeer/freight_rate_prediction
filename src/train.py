
import os
import pickle

import numpy as np
import pandas as pd
import lightgbm as lgb

from catboost import CatBoostRegressor

from sklearn.linear_model import LinearRegression
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from features import (
    CAT_COLS,
    FEATURE_COLS,
    build_lookups,
    create_features,
    remove_label_outliers,
)


# =====================================================
# 1. LOAD DATA
# =====================================================

train_all = pd.read_csv("data/train_test.csv")
validation = pd.read_csv("data/validation.csv")

train_all["date"] = pd.to_datetime(train_all["date"])

print("Training data:", train_all.shape)
print("Official validation data:", validation.shape)


# =====================================================
# 2. SPLIT DATA BY DATE
# =====================================================

# January-August for training
# September-October for internal validation

train = train_all[
    train_all["date"] < "2025-09-01"
].copy()

val = train_all[
    train_all["date"] >= "2025-09-01"
].copy()

print("\nTraining rows:", len(train))
print("Internal validation rows:", len(val))


# =====================================================
# 3. CLEAN TRAINING DATA
# =====================================================

# Only clean training labels.
# Keep validation data untouched for fair evaluation.

train_clean = remove_label_outliers(train)


# =====================================================
# 4. CREATE FEATURES
# =====================================================

lookups = build_lookups(train_clean, val)

train_feat = create_features(train_clean, lookups)
val_feat = create_features(val, lookups)

X_train = train_feat[FEATURE_COLS].copy()
X_val = val_feat[FEATURE_COLS].copy()

# Predict log(rate per mile)
y_train = np.log(
    train_feat["posted_rate"] / train_feat["distance"]
)

y_val = np.log(
    val_feat["posted_rate"] / val_feat["distance"]
)

# Actual shipment prices
actual = val_feat["posted_rate"].to_numpy()
distance = val_feat["distance"].to_numpy()

results = []


# =====================================================
# 5. LANE MEDIAN BASELINE
# =====================================================

print("\n========== LANE MEDIAN BASELINE ==========")

# Calculate rate per mile from training data
train_rpm = (
    train_clean["posted_rate"] / train_clean["distance"]
)

# Median rate for each pickup, delivery and equipment combination
lane_rates = train_rpm.groupby(
    [
        train_clean["pickup"],
        train_clean["delivery"],
        train_clean["equipment"],
    ]
).median()

# Equipment median for unseen lanes
equipment_rates = train_rpm.groupby(
    train_clean["equipment"]
).median()

# Overall median as final fallback
overall_rate = train_rpm.median()

baseline_predictions = []

for _, row in val.iterrows():

    lane = (
        row["pickup"],
        row["delivery"],
        row["equipment"],
    )

    # First use the lane median
    rate = lane_rates.get(lane, np.nan)

    # If lane is unseen, use equipment median
    if pd.isna(rate):
        rate = equipment_rates.get(
            row["equipment"],
            overall_rate
        )

    # Final fallback
    if pd.isna(rate):
        rate = overall_rate

    baseline_predictions.append(
        rate * row["distance"]
    )

baseline_predictions = np.array(baseline_predictions)

# Calculate errors
baseline_mae = np.mean(
    np.abs(actual - baseline_predictions)
)

baseline_rmse = np.sqrt(
    np.mean((actual - baseline_predictions) ** 2)
)

print(f"Lane Median MAE:  ${baseline_mae:.2f}")
print(f"Lane Median RMSE: ${baseline_rmse:.2f}")

results.append({
    "model": "Lane Median",
    "MAE": baseline_mae,
    "RMSE": baseline_rmse,
})


# =====================================================
# 6. LINEAR REGRESSION BASELINE
# =====================================================

print("\n========== LINEAR REGRESSION BASELINE ==========")

# Separate numerical and categorical columns
NUM_COLS = [
    col for col in FEATURE_COLS
    if col not in CAT_COLS
]

# Fill missing numerical values and scale them
numeric_features = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

# Fill missing categories and convert them into numerical columns
categorical_features = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

# Apply the correct preprocessing to each column
preprocessor = ColumnTransformer([
    ("numeric", numeric_features, NUM_COLS),
    ("categorical", categorical_features, CAT_COLS),
])

# Create Linear Regression pipeline
linear_model = Pipeline([
    ("preprocessor", preprocessor),
    ("regression", LinearRegression()),
])

# Train Linear Regression
linear_model.fit(X_train, y_train)

# Predict rate per mile and convert to total shipment price
linear_predictions = (
    np.exp(linear_model.predict(X_val)) * distance
)

# Evaluate Linear Regression
linear_mae = np.mean(
    np.abs(actual - linear_predictions)
)

linear_rmse = np.sqrt(
    np.mean((actual - linear_predictions) ** 2)
)

print(f"Linear Regression MAE:  ${linear_mae:.2f}")
print(f"Linear Regression RMSE: ${linear_rmse:.2f}")

results.append({
    "model": "Linear Regression",
    "MAE": linear_mae,
    "RMSE": linear_rmse,
})


# =====================================================
# 7. LIGHTGBM MODEL
# =====================================================

print("\n========== LIGHTGBM MODEL ==========")

# Use the same category definitions in train and validation

lgb_categories = {}

X_train_lgb = X_train.copy()
X_val_lgb = X_val.copy()

for col in CAT_COLS:

    categories = pd.Index(
        X_train_lgb[col].astype(str).unique()
    ).union(
        pd.Index(X_val_lgb[col].astype(str).unique())
    )

    lgb_categories[col] = categories.tolist()

    X_train_lgb[col] = pd.Categorical(
        X_train_lgb[col].astype(str),
        categories=categories
    )

    X_val_lgb[col] = pd.Categorical(
        X_val_lgb[col].astype(str),
        categories=categories
    )


# Create LightGBM model
lgb_model = lgb.LGBMRegressor(
    n_estimators=2000,
    learning_rate=0.03,
    num_leaves=63,
    min_child_samples=20,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    verbose=-1,
)

# Train with early stopping
lgb_model.fit(
    X_train_lgb,
    y_train,
    eval_set=[(X_val_lgb, y_val)],
    callbacks=[
        lgb.early_stopping(50, verbose=False)
    ],
)

# Convert predictions back to total shipment price
lgb_predictions = (
    np.exp(lgb_model.predict(X_val_lgb)) * distance
)

# Evaluate LightGBM
lgb_mae = np.mean(
    np.abs(actual - lgb_predictions)
)

lgb_rmse = np.sqrt(
    np.mean((actual - lgb_predictions) ** 2)
)

print(f"LightGBM MAE:  ${lgb_mae:.2f}")
print(f"LightGBM RMSE: ${lgb_rmse:.2f}")
print("Best iteration:", lgb_model.best_iteration_)

results.append({
    "model": "LightGBM",
    "MAE": lgb_mae,
    "RMSE": lgb_rmse,
})


# =====================================================
# 8. CATBOOST MODEL
# =====================================================

print("\n========== CATBOOST MODEL ==========")

# CatBoost accepts categorical columns as strings
X_train_cb = X_train.copy()
X_val_cb = X_val.copy()

for col in CAT_COLS:
    X_train_cb[col] = X_train_cb[col].astype(str)
    X_val_cb[col] = X_val_cb[col].astype(str)


# Settings checked with the CatBoost tuning experiment
cb_model = CatBoostRegressor(
    iterations=2500,
    learning_rate=0.04,
    depth=6,
    loss_function="RMSE",
    random_seed=42,
    verbose=False,
)

# Train CatBoost
cb_model.fit(
    X_train_cb,
    y_train,
    cat_features=CAT_COLS,
    eval_set=(X_val_cb, y_val),
    early_stopping_rounds=50,
)

# Convert predictions back to total shipment price
cb_predictions = (
    np.exp(cb_model.predict(X_val_cb)) * distance
)

# Evaluate CatBoost
cb_mae = np.mean(
    np.abs(actual - cb_predictions)
)

cb_rmse = np.sqrt(
    np.mean((actual - cb_predictions) ** 2)
)

print(f"CatBoost MAE:  ${cb_mae:.2f}")
print(f"CatBoost RMSE: ${cb_rmse:.2f}")
print("Best iteration:", cb_model.get_best_iteration())

results.append({
    "model": "CatBoost",
    "MAE": cb_mae,
    "RMSE": cb_rmse,
})


# =====================================================
# 9. COMPARE ALL FOUR MODELS
# =====================================================

print("\n========== MODEL COMPARISON ==========")

results_df = pd.DataFrame(results)

results_df = results_df.sort_values("MAE")

print(results_df.to_string(index=False))

os.makedirs("reports", exist_ok=True)

results_df.to_csv(
    "reports/validation_results.csv",
    index=False
)


# =====================================================
# 10. SELECT THE BEST TREE MODEL
# =====================================================

# Both baselines are included for comparison.
# Select the final model between LightGBM and CatBoost.

if cb_mae < lgb_mae:

    winner = "CatBoost"

    best_trees = max(
        1,
        cb_model.get_best_iteration() + 1
    )

else:

    winner = "LightGBM"

    best_trees = max(
        1,
        lgb_model.best_iteration_
    )

print("\nSelected model:", winner)
print("Selected number of trees:", best_trees)


# =====================================================
# 11. RETRAIN USING ALL JANUARY-OCTOBER DATA
# =====================================================

print("\n========== FINAL MODEL TRAINING ==========")

# Use all available labelled training data
full_train = remove_label_outliers(train_all)

final_lookups = build_lookups(
    full_train,
    validation
)

full_feat = create_features(
    full_train,
    final_lookups
)

X_full = full_feat[FEATURE_COLS].copy()

y_full = np.log(
    full_feat["posted_rate"] / full_feat["distance"]
)


# =====================================================
# 12. RETRAIN LINEAR REGRESSION
# =====================================================

print("\nTraining final Linear Regression baseline...")

# Create a fresh pipeline for the complete training data
final_linear_model = Pipeline([
    ("preprocessor", ColumnTransformer([
        ("numeric", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]), NUM_COLS),

        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore")),
        ]), CAT_COLS),
    ])),

    ("regression", LinearRegression()),
])

# Train on all January-October data
final_linear_model.fit(X_full, y_full)


# =====================================================
# 13. TRAIN THE WINNING TREE MODEL
# =====================================================

final_lgb_categories = None

if winner == "CatBoost":

    X_full_cb = X_full.copy()

    for col in CAT_COLS:
        X_full_cb[col] = X_full_cb[col].astype(str)

    final_model = CatBoostRegressor(
        iterations=best_trees,
        learning_rate=0.04,
        depth=6,
        loss_function="RMSE",
        random_seed=42,
        verbose=False,
    )

    final_model.fit(
        X_full_cb,
        y_full,
        cat_features=CAT_COLS,
    )

else:

    X_full_lgb = X_full.copy()

    # Create validation features to get the category values
    validation_feat = create_features(
        validation,
        final_lookups
    )

    # Include validation categories for unseen cities and lanes
    final_lgb_categories = {}

    for col in CAT_COLS:

        categories = pd.Index(
            X_full_lgb[col].astype(str).unique()
        ).union(
            pd.Index(
                validation_feat[col].astype(str).unique()
            )
        )

        final_lgb_categories[col] = categories.tolist()

        X_full_lgb[col] = pd.Categorical(
            X_full_lgb[col].astype(str),
            categories=categories
        )

    final_model = lgb.LGBMRegressor(
        n_estimators=best_trees,
        learning_rate=0.03,
        num_leaves=63,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        verbose=-1,
    )

    final_model.fit(
        X_full_lgb,
        y_full,
    )


# =====================================================
# 14. SAVE BOTH MODELS
# =====================================================

os.makedirs("models", exist_ok=True)

model_bundle = {
    "model_name": winner,
    "model": final_model,
    "linear_baseline_model": final_linear_model,
    "lookups": final_lookups,
    "feature_cols": FEATURE_COLS,
    "cat_cols": CAT_COLS,
    "lgb_categories": final_lgb_categories,
}

with open("models/model_bundle.pkl", "wb") as file:
    pickle.dump(model_bundle, file)

print("\nFinal models saved successfully!")
print("Winning model:", winner)
print("Linear Regression baseline: saved")
print("File: models/model_bundle.pkl")
