
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(exist_ok=True)

# Load datasets and model results
df = pd.read_csv(
    DATA_DIR / "cleaned_workload.csv",
    parse_dates=["Timestamp"]
)

results = pd.read_csv("reports/cpu_prediction_results.csv", index_col=0)

# --------------------------------------------------
# 1. Investigate memory values above 100%
# --------------------------------------------------
print("\nMemory readings above 100%:")
print(
    df.loc[
        df["Memory usage [%]"] > 100,
        ["Node-ID", "Timestamp", "Memory usage [%]"]
    ].to_string(index=False)
)

# --------------------------------------------------
# 2. CPU utilization distribution
# --------------------------------------------------
plt.figure(figsize=(9, 5))
plt.hist(df["CPU usage [%]"], bins=50)
plt.xlabel("CPU utilization (%)")
plt.ylabel("Number of observations")
plt.title("Distribution of CPU Utilization")
plt.tight_layout()
plt.savefig(REPORT_DIR / "cpu_distribution.png", dpi=150)
plt.close()

# --------------------------------------------------
# 3. Memory utilization distribution
# Exclude the single invalid-range value from this plot only.
# The original data remains unchanged.
# --------------------------------------------------
valid_memory = df.loc[
    df["Memory usage [%]"].between(0, 100),
    "Memory usage [%]"
]

plt.figure(figsize=(9, 5))
plt.hist(valid_memory, bins=50)
plt.xlabel("Memory utilization (%)")
plt.ylabel("Number of observations")
plt.title("Distribution of Memory Utilization (0–100%)")
plt.tight_layout()
plt.savefig(REPORT_DIR / "memory_distribution.png", dpi=150)
plt.close()

# --------------------------------------------------
# 4. CPU history for one VM
# --------------------------------------------------
vm_id = df["Node-ID"].iloc[0]
vm_data = df[df["Node-ID"] == vm_id].sort_values("Timestamp")

plt.figure(figsize=(12, 5))
plt.plot(
    vm_data["Timestamp"],
    vm_data["CPU usage [%]"],
    linewidth=0.8
)
plt.xlabel("Timestamp")
plt.ylabel("CPU utilization (%)")
plt.title(f"CPU Utilization Over Time — {vm_id}")
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig(REPORT_DIR / "cpu_timeseries.png", dpi=150)
plt.close()

# --------------------------------------------------
# 5. Compare prediction metrics
# --------------------------------------------------
metrics = ["MAE", "RMSE"]

ax = results[metrics].plot(
    kind="bar",
    figsize=(9, 5)
)
ax.set_ylabel("Error (CPU percentage points)")
ax.set_title("Prediction Error: Baseline vs Random Forest")
ax.set_xticklabels(ax.get_xticklabels(), rotation=0)
plt.tight_layout()
plt.savefig(REPORT_DIR / "model_comparison.png", dpi=150)
plt.close()

print("\nModel results:")
print(results.round(4))

print("\nCharts saved in:", REPORT_DIR.resolve())
print("Created:")
print("- cpu_distribution.png")
print("- memory_distribution.png")
print("- cpu_timeseries.png")
print("- model_comparison.png")
