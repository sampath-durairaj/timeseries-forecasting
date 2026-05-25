import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.metrics import mean_absolute_error, mean_squared_error

# Load data
df = pd.read_csv("data/sales_data.csv")
df['date'] = pd.to_datetime(df['date'])
df.set_index('date', inplace=True)

# Plot data
df['sales'].plot(title="Sales Data", figsize=(10,5))
plt.show()

# -------------------------------
# 1. Check Stationarity (ADF Test)
# -------------------------------
result = adfuller(df['sales'])
print("ADF Statistic:", result[0])
print("p-value:", result[1])

if result[1] > 0.05:
    print("Data is NOT stationary → applying differencing")
    df['sales_diff'] = df['sales'].diff().dropna()
else:
    print("Data is stationary")

# -------------------------------
# 2. Train/Test Split
# -------------------------------
train_size = int(len(df) * 0.8)
train, test = df.iloc[:train_size], df.iloc[train_size:]

# -------------------------------
# 3. Build SARIMA Model
# (p,d,q) x (P,D,Q,s)
# -------------------------------
model = SARIMAX(train['sales'],
                order=(1,1,1),
                seasonal_order=(1,1,1,7))  # weekly seasonality

model_fit = model.fit()

print(model_fit.summary())

# -------------------------------
# 4. Forecast
# -------------------------------
forecast = model_fit.forecast(steps=len(test))

# -------------------------------
# 5. Evaluation
# -------------------------------
mae = mean_absolute_error(test['sales'], forecast)
rmse = np.sqrt(mean_squared_error(test['sales'], forecast))

print(f"MAE: {mae}")
print(f"RMSE: {rmse}")

# -------------------------------
# 6. Plot Results
# -------------------------------
plt.figure(figsize=(10,5))
plt.plot(train.index, train['sales'], label='Train')
plt.plot(test.index, test['sales'], label='Test')
plt.plot(test.index, forecast, label='Forecast', linestyle='--')
plt.legend()
plt.title("SARIMA Forecast")
plt.show()