
import os
import pandas as pd
import matplotlib.pyplot as plt

# Create reports folder
os.makedirs("reports", exist_ok=True)

# Load training data
df = pd.read_csv("data/train_test.csv")

# Prepare date and rate per mile
df["date"] = pd.to_datetime(df["date"])
df = df[df["distance"] > 0].copy()
df["rate_per_mile"] = df["posted_rate"] / df["distance"]

# 1. Daily freight rate trend
daily = df.groupby("date")["rate_per_mile"].median()
weekly_trend = daily.rolling(7).mean()

plt.figure(figsize=(10, 5))
plt.plot(daily.index, daily.values, alpha=0.4, label="Daily median")
plt.plot(weekly_trend.index, weekly_trend.values, label="7-day average")
plt.title("Daily Freight Rate Trend")
plt.xlabel("Date")
plt.ylabel("Rate per mile ($)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/daily_trend.png")
plt.close()

# 2. Monthly freight rate trend
monthly = df.groupby(
    df["date"].dt.to_period("M")
)["rate_per_mile"].median()

plt.figure(figsize=(9, 5))
plt.plot(monthly.index.astype(str), monthly.values, marker="o")
plt.title("Monthly Median Freight Rate per Mile")
plt.xlabel("Month")
plt.ylabel("Rate per mile ($)")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("reports/monthly_trend.png")
plt.close()

# 3. Rate per mile by equipment
equipment = df.groupby("equipment")["rate_per_mile"].median()

plt.figure(figsize=(7, 5))
equipment.plot(kind="bar")
plt.title("Median Rate per Mile by Equipment")
plt.xlabel("Equipment")
plt.ylabel("Rate per mile ($)")
plt.xticks(rotation=0)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.savefig("reports/equipment_trend.png")
plt.close()

print("Plots saved successfully in the reports folder.")
