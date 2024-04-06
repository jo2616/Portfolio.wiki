
### Table of Contents
1. [Hierarchical Forecast Reconciliation](#1-hierarchical-forecast-reconciliation)


------

## 1. Hierarchical Forecast Reconciliation<sup name="a1">[[1]](#f1)</sup>

### Hierarchical Forecasting Methods:
There are specific hierarchical forecasting methods designed to enforce coherence across different levels of aggregation. These methods include hierarchical time series forecasting algorithms like optimal reconciliation methods, structural time series models, and forecast reconciliation techniques.

#### Reconciliation Techniques:
Reconciliation techniques aim to adjust forecasts at different levels to ensure coherence. These techniques involve adjusting forecasts to satisfy certain constraints or minimize discrepancies between levels.

1. MinT Reconciliation: MinT (Minimum Trace) reconciliation aims to find the most coherent set of forecasts across different levels of aggregation by minimizing the trace of the covariance matrix of forecast errors.

2. OLS Reconciliation: Ordinary Least Squares (OLS) reconciliation involves regressing the forecasts at lower levels on the forecasts at higher levels to find the best linear combination that reconciles the forecasts.

3. Proportional Adjustment: This simple technique involves scaling forecasts at lower levels so that they sum up to the forecasts at higher levels based on historical proportions.

#### Machine Learning Techniques:

1. Neural Network-Based Methods: Deep learning models, such as LSTM networks, can be trained to directly predict hierarchical time series and enforce coherence across levels.

2. Gradient Boosting Machines (GBMs): GBM-based algorithms, such as LightGBM or XGBoost, can handle hierarchical structures and automatically learn to reconcile forecasts.

#### Statistical Approaches:

1. State Space Models: Structural time series models, including dynamic linear models (DLMs) or hierarchical Bayesian models, can capture hierarchical dependencies and uncertainty propagation.

2. Bayesian Structural Time Series (BSTS): This Bayesian approach models the hierarchical structure explicitly and provides uncertainty estimates for the reconciled forecasts.

### Example using LSTM networks to forecast hierarchical time series and enforce coherence

```
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

# Generate synthetic data
num_series = 100
num_time_steps = 52  # Weekly data
num_monthly_steps = 12

# Generate weekly data for each series
weekly_data = np.random.rand(num_series, num_time_steps)

# Aggregate weekly data to monthly level
monthly_data = weekly_data.reshape(num_series, num_monthly_steps, -1).sum(axis=2)

# Define LSTM model
model = Sequential([
    LSTM(64, activation='relu', input_shape=(num_time_steps, 1)),
    Dense(1)
])

# Compile the model
model.compile(optimizer='adam', loss='mse')

# Train the model
X = weekly_data[:, :, np.newaxis]  # Add third dimension for LSTM input
y = monthly_data[:, np.newaxis]     # Add third dimension for LSTM input
model.fit(X, y, epochs=10, batch_size=32)

# Make predictions
weekly_forecasts = model.predict(X)
monthly_forecasts = weekly_forecasts.reshape(num_series, num_monthly_steps, -1).sum(axis=2)

# Display results
print("Monthly Forecasts:", monthly_forecasts)
```

In this code:

1. We generate synthetic weekly time series data for a specified number of series (num_series) and time steps (num_time_steps).
2. We aggregate the weekly data to the monthly level.
3. We define an LSTM model using TensorFlow/Keras with an input shape corresponding to the weekly time series data.
4. We compile the model using the mean squared error loss and the Adam optimizer.
5. We train the model using the weekly data as input and the aggregated monthly data as output.
6. We make predictions using the trained model.
7. We reshape the weekly forecasts to the monthly level by summing the weekly forecasts for each month.
8. Finally, we display the monthly forecasts.

<br />

------

### Example using GBM to reconcile weekly and monthly forecasts

```
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor

# Generate synthetic data
num_series = 100
num_time_steps = 52  # Weekly data
num_monthly_steps = 12

# Generate weekly data for each series
weekly_data = np.random.rand(num_series, num_time_steps)

# Aggregate weekly data to monthly level
monthly_data = weekly_data.reshape(num_series, num_monthly_steps, -1).sum(axis=2)

# Define and train the GBM model
gbm_model = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1)
gbm_model.fit(weekly_data, monthly_data)

# Generate weekly forecasts
weekly_forecasts = np.random.rand(num_series, num_time_steps)

# Aggregate weekly forecasts to monthly level
monthly_forecasts = weekly_forecasts.reshape(num_series, num_monthly_steps, -1).sum(axis=2)

# Reconcile weekly forecasts using the trained GBM model
reconciled_monthly_forecasts = gbm_model.predict(weekly_forecasts)

# Display results
print("Reconciled Monthly Forecasts:", reconciled_monthly_forecasts)
```

In this code:

1. We generate synthetic weekly time series data for a specified number of series (num_series) and time steps (num_time_steps).
2. We aggregate the weekly data to the monthly level.
3. We define and train a Gradient Boosting Regressor model (GradientBoostingRegressor) using the weekly data as input and the aggregated monthly data as output.
4. We generate synthetic weekly forecasts.
5. We aggregate the weekly forecasts to the monthly level.
6. We reconcile the weekly forecasts using the trained GBM model by predicting monthly forecasts based on the weekly forecasts.
7. We display the reconciled monthly forecasts.

<br />

------




<b name="f1">[1]</b> Spiliotis, E., Abolghasemi, M., Hyndman, R. J., Petropoulos, F., & Assimakopoulos, V. (2021). Hierarchical forecast reconciliation with machine learning. Applied Soft Computing, 112, 107756. (https://doi.org/10.1016/j.asoc.2021.107756). [↩](#a1)

[Back to top](#table-of-contents)

-----