import yfinance as yf
import numpy as np, matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import ruptures as rpt
# Load BTC data
df = yf.download("BTC-USD", start="2021-09-01", end="2023-05-01")
prices = df["Close"].values.reshape(-1,1)
# Scale & split
scaler = MinMaxScaler()
scaled = scaler.fit_transform(prices)
train_size = int(len(scaled)*0.8)
train, test = scaled[:train_size], scaled[train_size:]
# Create dataset
def create_ds(data, step=60):
    X, y = [], []
    for i in range(len(data)-step-1):
        X.append(data[i:i+step,0]); y.append(data[i+step,0])
    return np.array(X), np.array(y)
X_train, y_train = create_ds(train)
X_test, y_test = create_ds(test)
X_train = X_train.reshape(-1,60,1); X_test = X_test.reshape(-1,60,1)
# LSTM model
model = Sequential([
    LSTM(50, return_sequences=True, input_shape=(60,1)),
    LSTM(50), Dense(1)
])
model.compile(optimizer="adam", loss="mse")
model.fit(X_train, y_train, epochs=5, batch_size=32, verbose=0)

# Predictions
train_pred = scaler.inverse_transform(model.predict(X_train))
test_pred  = scaler.inverse_transform(model.predict(X_test))
y_test_inv = scaler.inverse_transform(y_test.reshape(-1,1))
# Change points with PELT
algo = rpt.Pelt("rbf").fit(test_pred.flatten())
cps = algo.predict(pen=10)
# Plot
plt.figure(figsize=(12,6))
plt.plot(df.index, prices, 'g', label="Real Price")
plt.plot(df.index[60:len(train_pred)+60], train_pred, 'c')
plt.plot(df.index[len(train_pred)+(60*2)+1:len(prices)-1], test_pred, 'b', label="Predicted")
for cp in cps: 
plt.axvline(df.index[len(train_pred)+cp], ls="--", c="r")
plt.legend(); 
plt.title("Crypto Price Prediction using LSTM + PELT")
plt.show()
