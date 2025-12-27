import numpy as np
import matplotlib.pyplot as plt

np.random.seed(42)

# ==================================================
# 1. FALSE ALARM RATE (FAR)
# ==================================================
data_far = np.random.normal(0, 1, 500)

threshold_far = 2  # too sensitive
detections_far = np.abs(data_far) > threshold_far
false_alarms = np.sum(detections_far)
far = false_alarms / len(data_far)

plt.figure(figsize=(16, 4))
plt.plot(data_far, alpha=0.7, label="Normal Data")
plt.scatter(
    np.where(detections_far),
    data_far[detections_far],
    color="red",
    s=60,
    label="False Alarms"
)
plt.axhline(
    threshold_far,
    linestyle="--",
    color="gray",
    label="Threshold"
)
plt.axhline(
    -threshold_far,
    linestyle="--",
    color="gray",
)
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
ax = plt.gca()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.show()

# ==================================================
# 2. ROOT CAUSE ANALYSIS (RCA)
# ==================================================
time_rca = np.arange(300)

temperature = np.random.normal(70, 3, 300)
pressure = np.random.normal(30, 2, 300)

# Root cause: pressure spike
pressure[180:200] += 15
temperature[180:200] += 2  # secondary effect

plt.figure(figsize=(9, 3))
plt.plot(time_rca, temperature, label="Temperature")
plt.plot(time_rca, pressure, label="Pressure")
plt.scatter(
    range(180, 200),
    pressure[180:200],
    color="red",
    s=50,
    label="Anomalous Period"
)
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
ax = plt.gca()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.show()

# ==================================================
# 3. LATENCY
# ==================================================
signal_latency = np.random.normal(0, 1, 300)

event_time = 120
signal_latency[event_time:] += 4  # event occurs

threshold_latency = 3
detections_latency = np.abs(signal_latency) > threshold_latency
detection_time = np.where(detections_latency)[0][0]
latency = detection_time - event_time

plt.figure(figsize=(9, 3))
plt.plot(signal_latency, label="Signal")
plt.axvline(event_time, color="orange", linestyle="--", label="Event Occurs")
plt.axvline(detection_time, color="red", linestyle="--", label="Detected")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
ax = plt.gca()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.show()

# ==================================================
# 4. CONCEPT DRIFT
# ==================================================
time_drift = np.arange(500)

data_drift = np.random.normal(
    loc=0 + 0.01 * time_drift,  # gradual mean drift
    scale=1,
    size=500
)

baseline_mean = np.mean(data_drift[:100])
baseline_std = np.std(data_drift[:100])

z_scores_drift = (data_drift - baseline_mean) / baseline_std
drift_flags = np.abs(z_scores_drift) > 3

plt.figure(figsize=(16, 4))
plt.plot(time_drift, data_drift, alpha=0.7, label="Data with Drift")
plt.scatter(
    time_drift[drift_flags],
    data_drift[drift_flags],
    color="red",
    s=40,
    label="Detected Anomalies"
)
plt.axhline(baseline_mean, linestyle="--", label="Original Baseline")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
ax = plt.gca()
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
plt.show()
