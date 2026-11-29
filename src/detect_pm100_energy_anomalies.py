
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest


# --------------------------------------------------
# PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT / "data" / "pm100" /
    "pm100_job_energy_candidates.csv"
)

REPORT_DIR = ROOT / "reports"
MODEL_DIR = ROOT / "models"

REPORT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

CONTAMINATION = 0.02
RANDOM_STATE = 42


# --------------------------------------------------
# LOAD DATA
# --------------------------------------------------

print("=" * 70)
print("PM100 ENERGY ANOMALY DETECTION - ISOLATION FOREST")
print("=" * 70)

print("\nLoading energy candidate dataset...")

df = pd.read_csv(INPUT_FILE)

print("Dataset shape:", df.shape)


# --------------------------------------------------
# DATA VALIDATION
# --------------------------------------------------

required_columns = [
    "job_id",
    "run_time_seconds",
    "num_nodes_alloc",
    "node_power_mean_w",
    "node_power_max_w",
    "observed_energy_kwh",
    "sample_coverage"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Missing required columns: {missing_columns}"
    )

if df["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs found.")

if df[required_columns].isnull().any().any():
    raise ValueError(
        "Missing values found in required columns."
    )

# Ensure numeric fields are valid
numeric_columns = [
    "run_time_seconds",
    "num_nodes_alloc",
    "node_power_mean_w",
    "node_power_max_w",
    "observed_energy_kwh",
    "sample_coverage"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

if not np.isfinite(df[numeric_columns]).all().all():
    raise ValueError("Non-finite numeric values found.")

if (df[numeric_columns] < 0).any().any():
    raise ValueError("Unexpected negative values found.")

if (df["num_nodes_alloc"] <= 0).any():
    raise ValueError("Invalid node allocation found.")


# --------------------------------------------------
# FEATURE ENGINEERING
# --------------------------------------------------

print("\nEngineering workload-aware features...")

# Resource-normalized power
df["mean_power_per_node_w"] = (
    df["node_power_mean_w"] / df["num_nodes_alloc"]
)

df["max_power_per_node_w"] = (
    df["node_power_max_w"] / df["num_nodes_alloc"]
)

# Resource-normalized energy
df["energy_per_node_kwh"] = (
    df["observed_energy_kwh"] / df["num_nodes_alloc"]
)

# Peak-to-average power ratio
df["peak_to_mean_power_ratio"] = (
    df["node_power_max_w"] /
    df["node_power_mean_w"].replace(0, np.nan)
)

# Features are log transformed to reduce skew.
# log1p supports zero values safely.
feature_columns = [
    "run_time_seconds",
    "num_nodes_alloc",
    "mean_power_per_node_w",
    "max_power_per_node_w",
    "energy_per_node_kwh",
    "peak_to_mean_power_ratio"
]

X = df[feature_columns].copy()

if X.isnull().any().any():
    raise ValueError(
        "Invalid values produced during feature engineering."
    )

X = np.log1p(X)

if not np.isfinite(X).all().all():
    raise ValueError(
        "Non-finite values found after log transformation."
    )


# --------------------------------------------------
# TRAIN ISOLATION FOREST
# --------------------------------------------------

print("\nTraining Isolation Forest...")

print("Number of jobs:", len(X))
print("Features:", feature_columns)
print("Contamination setting:", CONTAMINATION)

model = IsolationForest(
    n_estimators=200,
    max_samples="auto",
    contamination=CONTAMINATION,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

model.fit(X)

print("Model training completed.")


# --------------------------------------------------
# PREDICTIONS AND ANOMALY SCORES
# --------------------------------------------------

print("\nDetecting potential anomalies...")

predictions = model.predict(X)

# Isolation Forest returns:
#  1 = inlier
# -1 = outlier

df["anomaly_label"] = predictions

df["anomaly_status"] = np.where(
    predictions == -1,
    "Potential Anomaly",
    "Normal"
)

# Higher score means more unusual
df["anomaly_score"] = -model.score_samples(X)

df["decision_score"] = model.decision_function(X)


# --------------------------------------------------
# SUMMARY
# --------------------------------------------------

normal_count = int(
    (df["anomaly_label"] == 1).sum()
)

anomaly_count = int(
    (df["anomaly_label"] == -1).sum()
)

anomaly_percentage = (
    anomaly_count / len(df)
) * 100

print("\n" + "=" * 70)
print("ANOMALY DETECTION RESULTS")
print("=" * 70)

print("Total jobs:", len(df))
print("Normal jobs:", normal_count)
print("Potential anomalies:", anomaly_count)

print(
    "Potential anomaly percentage:",
    round(anomaly_percentage, 2), "%"
)


# --------------------------------------------------
# SAVE FULL RESULTS
# --------------------------------------------------

output_columns = [
    "job_id",
    "run_time_seconds",
    "num_nodes_alloc",
    "node_power_count",
    "sample_coverage",
    "node_power_mean_w",
    "node_power_max_w",
    "observed_energy_kwh",
    "mean_power_per_node_w",
    "max_power_per_node_w",
    "energy_per_node_kwh",
    "peak_to_mean_power_ratio",
    "anomaly_score",
    "decision_score",
    "anomaly_label",
    "anomaly_status"
]

results = df[output_columns].sort_values(
    "anomaly_score",
    ascending=False
)

results.to_csv(
    REPORT_DIR / "pm100_energy_anomaly_results.csv",
    index=False
)


# --------------------------------------------------
# SAVE POTENTIAL ANOMALIES
# --------------------------------------------------

anomalies = results[
    results["anomaly_label"] == -1
].copy()

anomalies.to_csv(
    REPORT_DIR / "pm100_potential_energy_anomalies.csv",
    index=False
)


# --------------------------------------------------
# TOP 20 MOST UNUSUAL JOBS
# --------------------------------------------------

top_20 = anomalies.head(20)

top_20.to_csv(
    REPORT_DIR / "pm100_top_20_energy_anomalies.csv",
    index=False
)

print("\nTOP 20 POTENTIAL ANOMALIES")

print(
    top_20[
        [
            "job_id",
            "run_time_seconds",
            "num_nodes_alloc",
            "observed_energy_kwh",
            "energy_per_node_kwh",
            "anomaly_score"
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# SAVE SUMMARY
# --------------------------------------------------

summary = pd.DataFrame({
    "metric": [
        "Total jobs",
        "Normal jobs",
        "Potential anomalies",
        "Potential anomaly percentage",
        "Contamination setting"
    ],
    "value": [
        len(df),
        normal_count,
        anomaly_count,
        round(anomaly_percentage, 4),
        CONTAMINATION
    ]
})

summary.to_csv(
    REPORT_DIR / "pm100_energy_anomaly_summary.csv",
    index=False
)


# --------------------------------------------------
# SAVE MODEL
# --------------------------------------------------

model_path = MODEL_DIR / "pm100_energy_isolation_forest.pkl"

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns,
        "log_transform": "log1p",
        "contamination": CONTAMINATION
    },
    model_path
)


# --------------------------------------------------
# FINAL OUTPUT
# --------------------------------------------------

print("\nFILES SAVED")
print("- reports/pm100_energy_anomaly_results.csv")
print("- reports/pm100_potential_energy_anomalies.csv")
print("- reports/pm100_top_20_energy_anomalies.csv")
print("- reports/pm100_energy_anomaly_summary.csv")
print("- models/pm100_energy_isolation_forest.pkl")

print("\nISOLATION FOREST DETECTION COMPLETE")
print("=" * 70)
