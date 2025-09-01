import numpy as np
import matplotlib.pyplot as plt
import ruptures as rpt
# Example: Generate synthetic Bitcoin-like price data
# (In practice, replace this with your real Bitcoin price dataset)
np.random.seed(42)
n = 1250
time = np.arange(n)
price = np.cumsum(np.random.randn(n)) * 50 + 20000
price[300:500] += np.linspace(0, 40000, 200)  # simulate a big surge
price[600:700] -= np.linspace(0, 20000, 100)  # simulate a drop
price[800:900] += np.linspace(0, 15000, 100)  # another increase
# Apply PELT change point detection
model = "rbf"  # model: can be "l2", "rbf", etc.
algo = rpt.Pelt(model=model).fit(price)
result = algo.predict(pen=10)  # penalty parameter controls sensitivity
# Plotting
plt.figure(figsize=(12,6))
plt.plot(time, price, label="Bitcoin Price")
for cp in result:
    plt.axvline(cp, color="red", linestyle="--", label="Change Point" if cp == result[0] else "")
plt.title("Bitcoin Price with Change Points Detected by PELT Algorithm")
plt.xlabel("Time")
plt.ylabel("Price")
plt.legend()
plt.show()
