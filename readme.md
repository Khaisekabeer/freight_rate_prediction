# Freight Rate Prediction

This project predicts the posted rate, in dollars, for a freight load. It uses the load's pickup and delivery cities, distance, equipment type, weight and date.

I trained on loads from January to October 2025 and predicted the 12,000 loads from November and December 2025 in `data/validation.csv`. The final model is **CatBoost**. It is off by about **$106 per load** on average, compared with $144 for a simple lane-average baseline.

The full write-up, with the data analysis, the model choice and the December chart, is in `report.pdf`.

---

## Results

All four models were checked on the same hold-out months, September and October 2025, which none of them saw in training.

| Model | MAE (average error) | RMSE |
|---|---|---|
| **CatBoost (selected)** | **$105.56** | $631.63 |
| LightGBM | $105.73 | $631.57 |
| Linear Regression | $109.87 | $630.54 |
| Lane median (baseline) | $143.67 | $642.61 |

- **MAE** is the average size of the error in dollars. It's the main score here.
- **RMSE** penalises big misses more. It's high for every model because a small number of loads have unusual prices that nothing in the data explains.

---

## How to run it

You need **Python 3.11 or newer**. I tested it with Python 3.13 on Windows. Run every command from the project folder.

### 1. Get the code

```bash
git clone https://github.com/Khaisekabeer/freight_rate_prediction.git
cd freight_rate_prediction
```

### 2. Create a virtual environment (recommended)

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install the packages

```bash
python -m pip install -r requirements.txt
```

### 4. Train the models

```bash
python src/train.py
```

This trains and compares the four models, picks the one with the lowest average error, retrains it on all of January to October, and saves it to `models/model_bundle.pkl`. It takes a few minutes on a normal laptop.

The last lines of the output should look like this:

```
Selected model: CatBoost
...
Final models saved successfully!
File: models/model_bundle.pkl
```

> The trained model file isn't stored in the repository, so run this step before step 5.

### 5. Make the predictions

```bash
python src/predict.py
```

This writes two files:

- `validation_predictions.csv` has one predicted rate for each of the 12,000 November–December loads, in the same order as the template.
- `data/december_chart_inputs.csv` gets a predicted rate for each day of December.

### 6. Check the output with the official scorer

```bash
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
```

If everything is correct, you'll see:

```
Validated 12,000 final predictions.
Validated 31 fixed December predictions.
```

It also saves the December chart to `scorer_results/candidate_december.png`.

### Optional extras

```bash
python src/eda.py            # data checks: missing values, negative weights, outliers, new cities
python src/plots.py          # monthly, daily and equipment trend charts, saved in reports/
python src/tune_catboost.py  # CatBoost settings search with a heatmap (about 15 minutes)
```

---

## What's in the project

```
├── data/
│   ├── train_test.csv                   labelled loads, Jan–Oct 2025
│   ├── validation.csv                   loads to predict, Nov–Dec 2025
│   ├── validation_predictions_template.csv   blank template (left as provided)
│   └── december_chart_inputs.csv        December days, filled in by predict.py
├── src/
│   ├── features.py       cleaning and feature building, shared by training and prediction
│   ├── train.py          date-based split, trains and compares the models, saves the winner
│   ├── predict.py        loads the saved model and writes the prediction files
│   ├── tune_catboost.py  tries CatBoost settings and draws a heatmap
│   ├── eda.py            data quality checks
│   └── plots.py          trend charts
├── reports/              validation results, tuning results and charts
├── score.py              official validator from the assessment
├── validation_predictions.csv   final submission file
├── report.pdf            written report
└── requirements.txt
```

---

## How I approached it

**Split by date, not at random.** The real job is to predict future months, so I trained on January to August and tested on September and October. A random split would let the model see prices from later in the year, and the scores would look better than they really are.

**Predict the price per mile, on a log scale.** Distance explains most of the price (correlation 0.91). Predicting log(rate ÷ distance) lets the model focus on what changes the price per mile, such as lane, equipment and timing. The result is converted back to dollars at the end.

**Clean the data carefully.**
- 292 training loads have negative weights. Their sizes match normal loads, so I treated the minus sign as a typo.
- 300 missing weights were filled with the median, and a flag column records that the weight was missing.
- About 600 loads priced at more than double or less than half their lane's usual rate were removed from the **training rows only**. The hold-out months were left untouched, so the scores are honest.

**Handle new lanes.** About 12% of the November–December loads are on lanes the model never saw. Pickup city, delivery city, map coordinates and distance are separate features alongside the lane, so the model can still price a new lane from what it knows about each end.

**Why CatBoost.** CatBoost and LightGBM scored almost the same. I tested 20 CatBoost settings, and all of them landed within $2 of each other, so the default settings were kept. CatBoost won on MAE and handles the city and lane categories natively, which keeps the pipeline simple.

**What I left out.** `market_index` and `quote_signal` made the hold-out score worse. They also aren't available in the December chart file, so the December predictions would have been flat. I dropped both on purpose.

---

## Known limits

- The typical error is small: the median miss is about $35, roughly 2% of the price. The worst 5% of loads make up about 60% of the total error. These are one-off prices the data gives no clue about.
- Loads on lanes the model hasn't seen are a little less accurate ($113 MAE against $105 for known lanes).
