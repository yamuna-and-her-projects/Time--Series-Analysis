# ==========================================
# PROJECT: TIME SERIES ANALYSIS AND FORECASTING
# ==========================================

# 1. Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# 2. Create Sample Dataset
np.random.seed(42)

dates = pd.date_range(start="2023-01-01", periods=36, freq="MS")
sales = 1000 + np.arange(36) * 50 + np.random.randint(-100, 100, 36)

df = pd.DataFrame({
    "Date": dates,
    "Sales": sales
})

print("TIME SERIES DATASET")
print(df.head())

# 3. Explore the Dataset
print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

# 4. Visualize Monthly Sales
plt.figure(figsize=(12, 5))
plt.plot(df["Date"], df["Sales"], marker="o", label="Monthly Sales")
plt.title("Monthly Sales Trend")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 5. Calculate and Visualize 3-Month Moving Average
df["Moving_Average"] = df["Sales"].rolling(window=3).mean()

plt.figure(figsize=(12, 5))
plt.plot(df["Date"], df["Sales"], label="Actual Sales")
plt.plot(df["Date"], df["Moving_Average"],
         label="3-Month Moving Average", linewidth=3)
plt.title("Sales with Moving Average")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 6. Calculate Monthly Percentage Growth
df["Growth"] = df["Sales"].pct_change() * 100

print("\nMonthly Sales Growth:")
print(df[["Date", "Sales", "Growth"]].tail())

# 7. Train a Linear Regression Model
X = np.arange(len(df)).reshape(-1, 1)
y = df["Sales"]

model = LinearRegression()
model.fit(X, y)

# 8. Forecast Sales for the Next 6 Months
future_X = np.arange(len(df), len(df) + 6).reshape(-1, 1)
future_sales = model.predict(future_X)

future_dates = pd.date_range(
    start=df["Date"].iloc[-1] + pd.DateOffset(months=1),
    periods=6,
    freq="MS"
)

forecast = pd.DataFrame({
    "Date": future_dates,
    "Predicted_Sales": future_sales
})

print("\nFUTURE SALES FORECAST")
print(forecast.round(2))

# 9. Plot Actual and Forecast Sales
plt.figure(figsize=(12, 5))
plt.plot(df["Date"], df["Sales"], marker="o", label="Actual Sales")
plt.plot(future_dates, future_sales, marker="o",
         linestyle="--", color="red", label="Predicted Sales")
plt.title("Sales Forecasting - Next 6 Months")
plt.xlabel("Date")
plt.ylabel("Sales")
plt.legend()
plt.grid(True)
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# 10. Evaluate the Model on the Historical Training Data
# Note: These are training errors, not a test-set performance score.
historical_predictions = model.predict(X)

mae = mean_absolute_error(y, historical_predictions)
mse = mean_squared_error(y, historical_predictions)
rmse = np.sqrt(mse)

print("\nMODEL EVALUATION (TRAINING DATA)")
print("Mean Absolute Error:", round(mae, 2))
print("Mean Squared Error:", round(mse, 2))
print("Root Mean Squared Error:", round(rmse, 2))

# 11. Conclusion
print("\nPROJECT CONCLUSION")
print("Time Series Analysis completed successfully!")
print("Historical sales trends were analyzed.")
print("A 3-month moving average was calculated.")
print("Sales were forecasted for the next 6 months.")
