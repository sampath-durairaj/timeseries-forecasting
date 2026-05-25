##pip install pandas matplotlib statsmodels
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.arima.model import ARIMA

# Load data
df = pd.read_csv("data/sales_data.csv")

# Convert date column
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# Plot data
plt.figure(figsize=(10, 5))
plt.plot(df['sales'], label='Sales')
plt.title("Sales Over Time")
plt.legend()
plt.show()

# Train ARIMA model
model = ARIMA(df['sales'], order=(2, 1, 2))
model_fit = model.fit()

# Forecast next 6 months
forecast = model_fit.forecast(steps=6)

# Create future dates
future_dates = pd.date_range(start=df.index[-1], periods=7, freq='M')[1:]

# Plot forecast
plt.figure(figsize=(10, 5))
plt.plot(df.index, df['sales'], label='Actual')
plt.plot(future_dates, forecast, label='Forecast', linestyle='**')
plt.title("Sales Forecast")
plt.legend()
plt.show()

print("Forecasted values:")
print(forecast)