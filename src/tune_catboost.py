
# Tries different CatBoost settings and draws a heatmap of the results.
# Run it from the project folder: python src/tune_catboost.py

import gc
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from catboost import CatBoostRegressor

from features import (
    CAT_COLS,
    FEATURE_COLS,
    build_lookups,
    create_features,
    remove_label_outliers,
)


# depth = how complex each tree is, l2_leaf_reg = how strongly it's smoothed.
# The learning rate stays fixed; early stopping picks the number of trees.
DEPTHS = [4, 5, 6, 7, 8]
L2_VALUES = [1, 3, 10, 30]
LEARNING_RATE = 0.04


# Same split and features as train.py, so the scores are comparable
data = pd.read_csv("data/train_test.csv")
data["date"] = pd.to_datetime(data["date"])

train = data[data["date"] < "2025-09-01"].copy()
val = data[data["date"] >= "2025-09-01"].copy()

train_clean = remove_label_outliers(train)

lookups = build_lookups(train_clean, val)

train_feat = create_features(train_clean, lookups)
val_feat = create_features(val, lookups)

X_train = train_feat[FEATURE_COLS].copy()
X_val = val_feat[FEATURE_COLS].copy()

for col in CAT_COLS:
    X_train[col] = X_train[col].astype(str)
    X_val[col] = X_val[col].astype(str)

y_train = np.log(train_feat["posted_rate"] / train_feat["distance"])
y_val = np.log(val_feat["posted_rate"] / val_feat["distance"])

actual = val_feat["posted_rate"].to_numpy()
distance = val_feat["distance"].to_numpy()


# Train one CatBoost model and return its error in dollars
def train_and_score(depth, l2, seed=42):

    model = CatBoostRegressor(
        iterations=3000,
        learning_rate=LEARNING_RATE,
        depth=depth,
        l2_leaf_reg=l2,
        loss_function="RMSE",
        random_seed=seed,
        verbose=False,
        # My laptop ran out of memory without these limits
        used_ram_limit="2gb",
        thread_count=2,
        allow_writing_files=False,
    )

    model.fit(
        X_train,
        y_train,
        cat_features=CAT_COLS,
        eval_set=(X_val, y_val),
        early_stopping_rounds=100,
    )

    predictions = np.exp(model.predict(X_val)) * distance

    mae = np.mean(np.abs(actual - predictions))
    trees = model.get_best_iteration() + 1

    # Free memory before the next model starts
    del model
    gc.collect()

    return mae, trees


# ---------------- Grid search ----------------

results = []

for depth in DEPTHS:
    for l2 in L2_VALUES:

        mae, trees = train_and_score(depth, l2)

        print(f"depth={depth}  l2_leaf_reg={l2:<3}  MAE=${mae:.2f}  trees={trees}")

        results.append({
            "depth": depth,
            "l2_leaf_reg": l2,
            "MAE": mae,
            "trees": trees,
        })

results_df = pd.DataFrame(results)

os.makedirs("reports", exist_ok=True)
results_df.to_csv("reports/catboost_tuning.csv", index=False)


# ---------------- Heatmap ----------------
# Rows are depths, columns are l2 values, each cell is the error.
# Light blue = low error, dark blue = high error.

table = results_df.pivot(index="depth", columns="l2_leaf_reg", values="MAE")

blues = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#6aabf1", "#2370cd", "#0e3d7e"]
)

fig, ax = plt.subplots(figsize=(7, 5))

image = ax.imshow(table.values, cmap=blues, aspect="auto")

# White text on dark cells, dark text on light cells, so every number is readable
middle = (table.values.min() + table.values.max()) / 2

for row in range(len(table.index)):
    for col in range(len(table.columns)):

        value = table.values[row, col]
        text_color = "white" if value > middle else "#1a1a1a"

        ax.text(col, row, f"${value:.1f}", ha="center", va="center",
                color=text_color, fontsize=10)

best_row, best_col = np.unravel_index(table.values.argmin(), table.shape)

ax.add_patch(plt.Rectangle(
    (best_col - 0.5, best_row - 0.5), 1, 1,
    fill=False, edgecolor="#1a1a1a", linewidth=2,
))

ax.set_xticks(range(len(table.columns)))
ax.set_xticklabels(table.columns)
ax.set_yticks(range(len(table.index)))
ax.set_yticklabels(table.index)

ax.set_xlabel("l2_leaf_reg (higher = smoother model)")
ax.set_ylabel("depth (higher = more complex trees)")
ax.set_title("CatBoost error (MAE) for each setting\nLower is better, best one is boxed",
             loc="left")

colorbar = fig.colorbar(image, ax=ax)
colorbar.set_label("MAE ($)")

fig.tight_layout()
fig.savefig("reports/catboost_heatmap.png", dpi=150)
plt.close(fig)

print("\nHeatmap saved: reports/catboost_heatmap.png")


# ---------------- Seed check ----------------
# One run can be lucky, so the top 3 settings are retrained with 3 seeds
# and averaged. The current train.py settings (depth 6, l2 3) are added
# so we can see whether switching is actually worth it.

top3 = results_df.nsmallest(3, "MAE")[["depth", "l2_leaf_reg"]]
candidates = pd.concat([
    top3,
    pd.DataFrame([{"depth": 6, "l2_leaf_reg": 3}]),
]).drop_duplicates()

print("\nChecking the best settings with 3 random seeds...")

seed_results = []

for _, row in candidates.iterrows():

    maes = []

    for seed in [1, 2, 3]:
        mae, _ = train_and_score(int(row["depth"]), int(row["l2_leaf_reg"]), seed)
        maes.append(mae)

    seed_results.append({
        "depth": int(row["depth"]),
        "l2_leaf_reg": int(row["l2_leaf_reg"]),
        "average_MAE": np.mean(maes),
        "lowest_MAE": np.min(maes),
        "highest_MAE": np.max(maes),
    })

seed_df = pd.DataFrame(seed_results).sort_values("average_MAE")

seed_df.to_csv("reports/catboost_seed_check.csv", index=False)

print(seed_df.to_string(index=False))

best = seed_df.iloc[0]

print(f"\nBest settings: depth={int(best['depth'])}, l2_leaf_reg={int(best['l2_leaf_reg'])}, "
      f"learning_rate={LEARNING_RATE}")
print(f"Average MAE over 3 seeds: ${best['average_MAE']:.2f}")
