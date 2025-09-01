import yfinance as yf
import numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
# Download Bitcoin price data
df = yf.download("BTC-USD", start="2021-01-01", end="2023-05-01")
data = df[['Close']].values
# Normalize
scaler = MinMaxScaler()
scaled = scaler.fit_transform(data)
# Train/Test split
train_size = int(len(scaled)*0.8)
train, test = scaled[:train_size], scaled[train_size-60:]
# Create dataset
def create_ds(dataset, step=60):
    X, y = [], []
    for i in range(len(dataset)-step):
        X.append(dataset[i:i+step])
        y.append(dataset[i+step])
    return np.array(X), np.array(y)
X_train, y_train = create_ds(train)
X_test, y_test = create_ds(test)
# Build model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(60,1)),
    LSTM(50), Dense(1)
])
model.compile(optimizer='adam', loss='mse')
model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)
# Predictions
pred = model.predict(X_test)
pred = scaler.inverse_transform(pred)
y_test = scaler.inverse_transform(y_test)
# Plot
plt.figure(figsize=(12,6))
plt.plot(df.index, data, color="green", label="Train Crypto Price")
plt.plot(df.index[-len(y_test):], y_test, "r", label="Real Crypto Price")
plt.plot(df.index[-len(pred):], pred, "b", label="Predicted Crypto Price")
plt.title("Crypto Price Prediction")
plt.xlabel("Time"); plt.ylabel("Price")
plt.legend(); 
plt.show()
