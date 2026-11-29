
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest


ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "data" / "pm100" /
    "pm100_job_energy_candidates.csv"
)

PREVIOUS_RESULTS = (
    ROOT / "reports" /
    "pm100_energy_anomaly_results.csv"
)

REPORTS = ROOT / "reports"
MODELS = ROOT / "models"

CONTAMINATION = 0.02
RANDOM_STATE = 42


print("=" * 70)
print("PM100 POWER-FOCUSED ANOMALY DETECTION")
print("=" * 70)


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

df = pd.read_csv(INPUT)
previous = pd.read_csv(PREVIOUS_RESULTS)

print("\nDataset:", df.shape)

if df["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs found.")

if previous["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs in previous results.")


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

df["mean_power_per_node_w"] = (
    df["node_power_mean_w"] /
    df["num_nodes_alloc"]
)

df["max_power_per_node_w"] = (
    df["node_power_max_w"] /
    df["num_nodes_alloc"]
)

df["peak_to_mean_power_ratio"] = (
    df["node_power_max_w"] /
    df["node_power_mean_w"].replace(0, np.nan)
)

features = [
    "mean_power_per_node_w",
    "max_power_per_node_w",
    "peak_to_mean_power_ratio"
]

X = df[features].copy()

if X.isnull().any().any():
    raise ValueError("Missing feature values found.")

if not np.isfinite(X).all().all():
    raise ValueError("Non-finite feature values found.")

if (X < 0).any().any():
    raise ValueError("Negative feature values found.")

# Log transformation reduces skew
X = np.log1p(X)


# --------------------------------------------------
# TRAIN MODEL
# --------------------------------------------------

print("\nTraining power-focused Isolation Forest...")

model = IsolationForest(
    n_estimators=200,
    contamination=CONTAMINATION,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(X)

predictions = model.predict(X)

df["power_anomaly_label"] = predictions

df["power_anomaly_status"] = np.where(
    predictions == -1,
    "Potential Power Anomaly",
    "Normal"
)

df["power_anomaly_score"] = -model.score_samples(X)


# --------------------------------------------------
# COMPARE WITH FIRST MODEL
# --------------------------------------------------

previous = previous[
    ["job_id", "anomaly_label", "anomaly_score"]
]

df = df.merge(
    previous,
    on="job_id",
    how="left",
    validate="one_to_one"
)

if df["anomaly_label"].isna().any():
    raise ValueError("Some jobs did not match previous results.")

df["both_models_flagged"] = (
    (df["anomaly_label"] == -1) &
    (df["power_anomaly_label"] == -1)
)

df["only_workload_model_flagged"] = (
    (df["anomaly_label"] == -1) &
    (df["power_anomaly_label"] == 1)
)

df["only_power_model_flagged"] = (
    (df["anomaly_label"] == 1) &
    (df["power_anomaly_label"] == -1)
)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

workload_flags = df["anomaly_label"] == -1
power_flags = df["power_anomaly_label"] == -1

print("\nDETECTION SUMMARY")

print("Total jobs:", len(df))
print("Workload-energy model:", int(workload_flags.sum()))
print("Power-focused model:", int(power_flags.sum()))

print(
    "Flagged by both:",
    int(df["both_models_flagged"].sum())
)

print(
    "Only workload-energy model:",
    int(df["only_workload_model_flagged"].sum())
)

print(
    "Only power-focused model:",
    int(df["only_power_model_flagged"].sum())
)


# --------------------------------------------------
# NODE ALLOCATION COMPARISON
# --------------------------------------------------

node_comparison = df.groupby("num_nodes_alloc").agg(
    total_jobs=("job_id", "count"),
    workload_anomalies=("anomaly_label",
                        lambda x: (x == -1).sum()),
    power_anomalies=("power_anomaly_label",
                     lambda x: (x == -1).sum())
)

node_comparison["workload_anomaly_rate"] = (
    node_comparison["workload_anomalies"] /
    node_comparison["total_jobs"] * 100
)

node_comparison["power_anomaly_rate"] = (
    node_comparison["power_anomalies"] /
    node_comparison["total_jobs"] * 100
)

node_comparison = node_comparison.sort_values(
    "total_jobs",
    ascending=False
)

print("\nANOMALY RATE BY NODE ALLOCATION")
print(node_comparison.head(25).round(2))

node_comparison.to_csv(
    REPORTS / "pm100_power_anomaly_node_comparison.csv"
)


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output_columns = [
    "job_id",
    "num_nodes_alloc",
    "node_power_mean_w",
    "node_power_max_w",
    "observed_energy_kwh",
    "mean_power_per_node_w",
    "max_power_per_node_w",
    "peak_to_mean_power_ratio",
    "anomaly_label",
    "anomaly_score",
    "power_anomaly_label",
    "power_anomaly_status",
    "power_anomaly_score",
    "both_models_flagged",
    "only_workload_model_flagged",
    "only_power_model_flagged"
]

results = df[output_columns].sort_values(
    "power_anomaly_score",
    ascending=False
)

results.to_csv(
    REPORTS / "pm100_power_anomaly_results.csv",
    index=False
)

results[
    results["power_anomaly_label"] == -1
].to_csv(
    REPORTS / "pm100_potential_power_anomalies.csv",
    index=False
)

results[
    results["both_models_flagged"]
].to_csv(
    REPORTS / "pm100_common_anomalies.csv",
    index=False
)


# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

joblib.dump(
    {
        "model": model,
        "feature_columns": features,
        "log_transform": "log1p",
        "contamination": CONTAMINATION
    },
    MODELS / "pm100_power_isolation_forest.pkl"
)


# --------------------------------------------------
# TOP 20
# --------------------------------------------------

print("\nTOP 20 POWER ANOMALIES")

print(
    results[
        results["power_anomaly_label"] == -1
    ][
        [
            "job_id",
            "num_nodes_alloc",
            "mean_power_per_node_w",
            "max_power_per_node_w",
            "peak_to_mean_power_ratio",
            "power_anomaly_score"
        ]
    ].head(20).to_string(index=False)
)

print("\nFILES SAVED")
print("- reports/pm100_power_anomaly_results.csv")
print("- reports/pm100_potential_power_anomalies.csv")
print("- reports/pm100_common_anomalies.csv")
print("- reports/pm100_power_anomaly_node_comparison.csv")
print("- models/pm100_power_isolation_forest.pkl")

print("\nPOWER ANOMALY DETECTION COMPLETE")
print("=" * 70)
