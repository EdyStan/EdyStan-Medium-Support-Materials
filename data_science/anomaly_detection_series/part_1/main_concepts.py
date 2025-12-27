import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ==================================================
# 1. POINT ANOMALY
# ==================================================
signal = np.random.normal(10, 1, 300)
signal[150] = 20  # sudden spike

mean_s = np.mean(signal)
std_s = np.std(signal)
point_anomaly = np.abs((signal - mean_s) / std_s) > 3

fig1, ax1 = plt.subplots(figsize=(16, 4))

ax1.plot(signal, alpha=0.7)
ax1.scatter(
    np.where(point_anomaly),
    signal[point_anomaly],
    color="red",
    s=90,
    label="Point Anomaly"
)
ax1.set_xlabel("Time")
ax1.set_ylabel("Value")
ax1.legend()

# ==================================================
# 2. CONTEXTUAL ANOMALY
# ==================================================
hours = np.arange(24)
temperature = np.array([
    10, 9, 8, 7, 6, 6, 7, 9, 12, 15, 18, 20,
    22, 24, 25, 26, 27, 26, 24, 22, 20, 18, 15, 12
])

# Inject contextual anomaly: hot at night
temperature[2] = 25

fig2, ax2 = plt.subplots(figsize=(16, 4))

ax2.plot(hours, temperature, marker="o")
ax2.scatter(
    2,
    temperature[2],
    color="red",
    s=110,
    label="Contextual Anomaly"
)
ax2.set_xlabel("Hour of Day")
ax2.set_ylabel("Temperature")
ax2.legend()

# ==================================================
# 3. COLLECTIVE ANOMALY
# ==================================================
collective = np.random.normal(0, 1, 400)

# Inject collective anomaly: shifted segment
collective[180:240] = np.random.normal(3, 1, 60)

rolling_mean = np.convolve(
    collective,
    np.ones(30) / 30,
    mode="valid"
)

fig3, ax3 = plt.subplots(figsize=(16, 4))

ax3.plot(collective, alpha=0.6, label="Data")
ax3.plot(
    range(29, 29 + len(rolling_mean)),
    rolling_mean,
    color="red",
    linewidth=2,
    label="Rolling Mean (Collective Pattern)"
)
ax3.set_xlabel("Time")
ax3.set_ylabel("Value")
ax3.legend()

# ==================================================
# FINAL TOUCHES
# ==================================================
for ax in (ax1, ax2, ax3):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

for fig in (fig1, fig2, fig3):
    fig.tight_layout()

plt.show()
