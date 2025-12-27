import numpy as np
import matplotlib.pyplot as plt
from scipy import stats

# --------------------------------------------------
# Data Generation
# --------------------------------------------------
np.random.seed(42)
N_POINTS = 3000

height = np.random.normal(loc=170, scale=10, size=N_POINTS)
weight = np.random.normal(loc=70, scale=15, size=N_POINTS)

feature_space = np.column_stack((height, weight))

# --------------------------------------------------
# Statistics
# --------------------------------------------------
mean = np.mean(height)
median = np.median(height)
variance = np.var(height)
std_dev = np.std(height)

z_scores = (height - mean) / std_dev
threshold = 3
anomalies = np.abs(z_scores) > threshold

# Threshold in feature scale
thr_low = mean - threshold * std_dev
thr_high = mean + threshold * std_dev

# --------------------------------------------------
# Confidence Interval (99% for the mean)
# --------------------------------------------------
CONF_LEVEL = 0.99

ci_low, ci_high = stats.norm.interval(
    CONF_LEVEL,
    loc=mean,
    scale=std_dev / np.sqrt(len(height))
)

# --------------------------------------------------
# PDF
# --------------------------------------------------
x = np.linspace(min(height), max(height), 1000)
pdf = stats.norm.pdf(x, mean, std_dev)

# --------------------------------------------------
# Z-score example
# --------------------------------------------------
example_idx = np.argmax(np.abs(z_scores))
x_example = height[example_idx]
z_example = z_scores[example_idx]

# --------------------------------------------------
# Visualization
# --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(18, 4))

# ==================================================
# Plot 1: Distribution + Z-score + Confidence Interval
# ==================================================
axes[0].hist(
    height,
    bins=50,
    density=True,
    color="#1F77B4",
    alpha=0.6,
    label="Distribution"
)

axes[0].plot(x, pdf, color="#FF7F0E", linewidth=3, label="PDF")

# ---- Confidence Interval (shaded, larger) ----
axes[0].axvspan(
    ci_low,
    ci_high,
    color="#9467BD",
    alpha=0.35,
    label="Confidence Interval",
)

# ---- Mean ----
axes[0].axvline(
    mean,
    color="#2CA02C",
    linestyle="--",
    linewidth=2.5,
    label="Mean"
)

# ---- Z-score Threshold ----
axes[0].axvline(
    thr_low,
    color="#D62728",
    linestyle="--",
    linewidth=3,
    label="Threshold (Z = ±3)"
)
axes[0].axvline(thr_high, color="#D62728", linestyle="--", linewidth=3)

# ---- Anomalies ----
axes[0].scatter(
    height[anomalies],
    stats.norm.pdf(height[anomalies], mean, std_dev),
    color="#D62728",
    edgecolors="black",
    s=90,
    label="Anomalies",
    zorder=6
)

axes[0].set_title("Distribution with Z-score, Threshold, and 99% Confidence Interval")
axes[0].set_xlabel("Height (Feature)")
axes[0].set_ylabel("Density")
axes[0].legend()

axes[0].spines["top"].set_visible(False)
axes[0].spines["right"].set_visible(False)

# ==================================================
# Plot 2: 2D Feature Space
# ==================================================
axes[1].scatter(
    feature_space[~anomalies, 0],
    feature_space[~anomalies, 1],
    color="#1F77B4",
    alpha=0.35,
    s=18,
    label="Normal Observations"
)

axes[1].scatter(
    feature_space[anomalies, 0],
    feature_space[anomalies, 1],
    color="#D62728",
    marker="x",
    s=70,
    linewidths=2,
    label="Anomalies"
)

axes[1].axvline(
    mean,
    color="#2CA02C",
    linestyle="--",
    linewidth=2.5,
    label="Mean Height"
)

axes[1].set_title("2D Feature Space")
axes[1].set_xlabel("Height (Feature)")
axes[1].set_ylabel("Weight (Feature)")

axes[1].legend()
axes[1].spines["top"].set_visible(False)
axes[1].spines["right"].set_visible(False)

plt.tight_layout()
plt.show()
