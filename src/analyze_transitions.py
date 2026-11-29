
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPORTS = ROOT / "reports"
REPORTS.mkdir(exist_ok=True)

df = pd.read_csv(
    DATA / "cleaned_workload.csv",
    parse_dates=["Timestamp"]
)
df = df.sort_values(["Node-ID", "Timestamp"]).reset_index(drop=True)

g = df.groupby("Node-ID", sort=False)
cpu = "CPU usage [%]"

# Current and previous CPU values
df["cpu_lag_1"] = g[cpu].shift(1)
df["cpu_lag_2"] = g[cpu].shift(2)
df["cpu_lag_4"] = g[cpu].shift(4)

# Verify that all lag observations are exactly 15 minutes apart
t1 = g["Timestamp"].shift(1)
t2 = g["Timestamp"].shift(2)
t4 = g["Timestamp"].shift(4)

valid = (
    t1.eq(df["Timestamp"] - pd.Timedelta(minutes=15))
    & t2.eq(df["Timestamp"] - pd.Timedelta(minutes=30))
    & t4.eq(df["Timestamp"] - pd.Timedelta(minutes=60))
)

# Next reading and its timestamp
df["next_cpu"] = g[cpu].shift(-1)
next_time = g["Timestamp"].shift(-1)

valid &= next_time.eq(
    df["Timestamp"] + pd.Timedelta(minutes=15)
)

df = df.loc[valid].dropna(
    subset=["cpu_lag_1", "cpu_lag_2", "cpu_lag_4", "next_cpu"]
).copy()

# Only compare cases where current CPU is below 10%.
low_current = df[cpu] < 10

df["onset"] = (
    low_current & (df["next_cpu"] >= 10)
)

df["cpu_change_15m"] = df[cpu] - df["cpu_lag_1"]
df["cpu_change_30m"] = df[cpu] - df["cpu_lag_2"]
df["cpu_change_60m"] = df[cpu] - df["cpu_lag_4"]

analysis = df.loc[low_current].copy()

print("Low-current-CPU observations:", len(analysis))
print("Low-to-high transitions:", int(analysis["onset"].sum()))
print("Low-to-low observations:", int((~analysis["onset"]).sum()))

features = [
    cpu,
    "cpu_lag_1",
    "cpu_lag_2",
    "cpu_lag_4",
    "cpu_change_15m",
    "cpu_change_30m",
    "cpu_change_60m",
]

summary = analysis.groupby("onset")[features].agg(
    ["mean", "median", "std"]
)

print("\nFeature summary (False = no onset, True = onset):")
print(summary.round(3).to_string())

analysis.to_csv(
    REPORTS / "transition_analysis.csv",
    index=False
)

print("\nSaved detailed analysis to reports/transition_analysis.csv")
