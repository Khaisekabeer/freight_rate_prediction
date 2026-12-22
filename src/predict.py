
import pickle
import numpy as np
import pandas as pd

from features import create_features


with open("models/model_bundle.pkl", "rb") as file:
    bundle = pickle.load(file)

print("Loaded model:", bundle["model_name"])


def predict_rates(data):

    # Build features with the lookups saved at training time,
    # so new data is processed exactly like the training data
    data = create_features(data, bundle["lookups"])
    X = data[bundle["feature_cols"]].copy()

    for col in bundle["cat_cols"]:
        X[col] = X[col].astype(str)

        # LightGBM must see the same category list it was trained on
        if bundle["model_name"] == "LightGBM":
            X[col] = pd.Categorical(
                X[col],
                categories=bundle["lgb_categories"][col]
            )

    # The model gives log(rate per mile); turn it back into dollars
    log_rate = bundle["model"].predict(X)

    predicted_rate = np.exp(log_rate) * data["distance"].to_numpy()

    return np.round(predicted_rate, 2)


# ---------------- Validation predictions ----------------

validation = pd.read_csv("data/validation.csv")
template = pd.read_csv("data/validation_predictions_template.csv")

predictions = predict_rates(validation)

# Match by load_id, so the output follows the template's row order
output = template[["load_id"]].copy()
output["predicted_rate"] = pd.Series(
    predictions,
    index=validation["load_id"]
).reindex(output["load_id"]).to_numpy()

# The same checks score.py runs, so problems show up here first
assert len(output) == 12000
assert output["predicted_rate"].notna().all()
assert (output["predicted_rate"] > 0).all()

output.to_csv("validation_predictions.csv", index=False)

print("\nValidation predictions saved.")
print("Rows:", len(output))
print("Minimum rate:", round(output["predicted_rate"].min(), 2))
print("Median rate:", round(output["predicted_rate"].median(), 2))
print("Maximum rate:", round(output["predicted_rate"].max(), 2))


# ---------------- December chart ----------------
# Same load every day (Lexington to Fort Wayne), only the date changes.

december = pd.read_csv("data/december_chart_inputs.csv")

predictions = predict_rates(december)

december["predicted_rate"] = predictions

assert len(december) == 31
assert december["predicted_rate"].notna().all()
assert (december["predicted_rate"] > 0).all()

# score.py expects this exact file back, with the same columns,
# so the predictions are written into it
december.to_csv("data/december_chart_inputs.csv", index=False)

print("\nDecember predictions:")
print(december[["date", "predicted_rate"]].to_string(index=False))
