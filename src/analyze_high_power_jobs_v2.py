
import os
import numpy as np
import pandas as pd

# ==========================================================
# PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "pm100", "power_training_data_v2.csv"
)

PRED_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "allocation_aware",
    "allocation_aware_predictions.csv"
)

REPORT_DIR = os.path.join(
    BASE_DIR, "reports", "high_power_analysis_v2"
)

os.makedirs(REPORT_DIR, exist_ok=True)

# ==========================================================
# LOAD DATA
# ==========================================================

df = pd.read_csv(DATA_PATH)
pred = pd.read_csv(PRED_PATH)

df["start_time"] = pd.to_datetime(
    df["start_time"], utc=True
)

pred["start_time"] = pd.to_datetime(
    pred["start_time"], utc=True
)

df = df.sort_values(
    "start_time", kind="mergesort"
).reset_index(drop=True)

# ==========================================================
# RECREATE UNIQUE-TIMESTAMP CHRONOLOGICAL SPLIT
# ==========================================================

unique_times = np.sort(df["start_time"].dropna().unique())

cutoff_index = int(len(unique_times) * 0.80)
cutoff_time = pd.Timestamp(unique_times[cutoff_index])

train = df[df["start_time"] < cutoff_time].copy()
test = df[df["start_time"] >= cutoff_time].copy()

print("=" * 65)
print("HIGH-POWER JOB ANALYSIS V2")
print("=" * 65)

print("\nTRAINING JOBS:", len(train))
print("TEST JOBS:", len(test))
print("CUTOFF TIME:", cutoff_time)

# ==========================================================
# SELECT GLOBAL XGBOOST PREDICTIONS
# ==========================================================

pred = pred[
    pred["model"].str.strip() == "Global XGBoost"
].copy()

print("\nGLOBAL XGBOOST PREDICTIONS:", len(pred))

# Validate prediction IDs
if pred["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs found in Global XGBoost predictions.")

# Match using job_id
test = test.merge(
    pred[["job_id", "predicted_power_w", "actual_power_w"]],
    on="job_id",
    how="left",
    validate="one_to_one"
)

if test["predicted_power_w"].isna().any():
    missing = test["predicted_power_w"].isna().sum()
    raise ValueError(
        f"{missing} test jobs have missing predictions."
    )

# Verify actual power consistency
actual_difference = (
    test["node_power_mean"] - test["actual_power_w"]
).abs()

if actual_difference.max() > 0.01:
    raise ValueError(
        "Actual power values do not match between dataset and predictions."
    )

test = test.rename(
    columns={"predicted_power_w": "predicted_power"}
)

test["absolute_error"] = (
    test["node_power_mean"] - test["predicted_power"]
).abs()

test["error_bias"] = (
    test["predicted_power"] - test["node_power_mean"]
)

# ==========================================================
# 1. HIGH-POWER THRESHOLD
# ==========================================================

high_threshold = train["node_power_mean"].quantile(0.90)

test["power_group"] = np.where(
    test["node_power_mean"] > high_threshold,
    "High",
    "Other"
)

print("\nTRAINING 90TH PERCENTILE POWER THRESHOLD:")
print(f"{high_threshold:.2f} W ({high_threshold / 1000:.2f} kW)")

print("\nTEST POWER GROUP COUNTS:")
print(test["power_group"].value_counts().to_string())

# ==========================================================
# 2. RESOURCE DISTRIBUTION
# ==========================================================

resources = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "run_time"
]

print("\nTRAINING RESOURCE STATISTICS")
print(train[resources].describe().round(2).to_string())

print("\nTEST RESOURCE STATISTICS")
print(test[resources].describe().round(2).to_string())

resource_summary = pd.concat(
    {
        "Training": train[resources].describe().T,
        "Test": test[resources].describe().T
    },
    axis=1
)

resource_summary.to_csv(
    os.path.join(REPORT_DIR, "resource_distribution.csv")
)

# ==========================================================
# 3. HIGH-POWER VS OTHER JOBS
# ==========================================================

comparison_columns = resources + [
    "node_power_mean",
    "predicted_power",
    "absolute_error",
    "error_bias"
]

comparison = test.groupby("power_group")[
    comparison_columns
].agg(["count", "median", "mean"]).round(2)

print("\nHIGH-POWER VS OTHER JOBS")
print(comparison.to_string())

comparison.to_csv(
    os.path.join(REPORT_DIR, "high_vs_other_jobs.csv")
)

# ==========================================================
# 4. RESOURCE CONFIGURATION COVERAGE
# ==========================================================

resource_key = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc"
]

train_configs = set(
    map(tuple, train[resource_key].to_numpy())
)

test["configuration_seen_in_train"] = test[
    resource_key
].apply(tuple, axis=1).isin(train_configs)

print("\nTEST CONFIGURATION COVERAGE")
print(
    test["configuration_seen_in_train"]
    .value_counts()
    .to_string()
)

print("\nCONFIGURATION COVERAGE BY POWER GROUP")
print(
    test.groupby("power_group")[
        "configuration_seen_in_train"
    ].value_counts().to_string()
)

configuration_summary = (
    test.groupby(
        ["power_group", "configuration_seen_in_train"]
    )
    .size()
    .reset_index(name="job_count")
)

configuration_summary.to_csv(
    os.path.join(REPORT_DIR, "configuration_coverage.csv"),
    index=False
)

# ==========================================================
# 5. POWER RANGE ANALYSIS
# ==========================================================

power_bins = [
    0, 1000, 5000, 10000, 25000,
    50000, 75000, 100000, np.inf
]

power_labels = [
    "0-1 kW",
    "1-5 kW",
    "5-10 kW",
    "10-25 kW",
    "25-50 kW",
    "50-75 kW",
    "75-100 kW",
    "Above 100 kW"
]

test["actual_power_range"] = pd.cut(
    test["node_power_mean"],
    bins=power_bins,
    labels=power_labels,
    right=False
)

power_range_summary = test.groupby(
    "actual_power_range",
    observed=False
).agg(
    job_count=("job_id", "size"),
    actual_median_w=("node_power_mean", "median"),
    predicted_median_w=("predicted_power", "median"),
    mae_w=("absolute_error", "mean"),
    mean_bias_w=("error_bias", "mean")
).round(2)

print("\nERROR BY ACTUAL POWER RANGE")
print(power_range_summary.to_string())

power_range_summary.to_csv(
    os.path.join(REPORT_DIR, "error_by_power_range.csv")
)

# ==========================================================
# 6. ERROR BY NODE ALLOCATION
# ==========================================================

node_summary = test.groupby("num_nodes_alloc").agg(
    job_count=("job_id", "size"),
    actual_median_w=("node_power_mean", "median"),
    actual_max_w=("node_power_mean", "max"),
    predicted_median_w=("predicted_power", "median"),
    mae_w=("absolute_error", "mean"),
    mean_bias_w=("error_bias", "mean")
).sort_values(
    "actual_median_w", ascending=False
).round(2)

print("\nPOWER STATISTICS BY NODE COUNT")
print(node_summary.head(30).to_string())

node_summary.to_csv(
    os.path.join(REPORT_DIR, "power_by_node_count.csv")
)

# ==========================================================
# 7. LARGEST PREDICTION ERRORS
# ==========================================================

largest = test.nlargest(50, "absolute_error")

largest_columns = [
    "job_id",
    "start_time",
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "run_time",
    "node_power_mean",
    "predicted_power",
    "absolute_error",
    "error_bias",
    "power_group",
    "configuration_seen_in_train"
]

print("\nTOP 30 LARGEST PREDICTION ERRORS")
print(
    largest[largest_columns]
    .head(30)
    .to_string(index=False)
)

largest[largest_columns].to_csv(
    os.path.join(REPORT_DIR, "top_50_prediction_errors.csv"),
    index=False
)

# ==========================================================
# 8. SUMMARY
# ==========================================================

high_jobs = test[test["power_group"] == "High"]

summary = pd.DataFrame({
    "metric": [
        "training_jobs",
        "test_jobs",
        "cutoff_time",
        "high_power_threshold_w",
        "high_power_test_jobs",
        "other_test_jobs",
        "test_mae_w",
        "test_rmse_w",
        "test_mean_bias_w",
        "high_power_mae_w",
        "high_power_mean_bias_w"
    ],
    "value": [
        len(train),
        len(test),
        str(cutoff_time),
        high_threshold,
        len(high_jobs),
        len(test) - len(high_jobs),
        test["absolute_error"].mean(),
        np.sqrt(
            np.mean(
                (test["node_power_mean"] - test["predicted_power"]) ** 2
            )
        ),
        test["error_bias"].mean(),
        high_jobs["absolute_error"].mean(),
        high_jobs["error_bias"].mean()
    ]
})

summary.to_csv(
    os.path.join(REPORT_DIR, "analysis_summary.csv"),
    index=False
)

# ==========================================================
# COMPLETION
# ==========================================================

print("\n" + "=" * 65)
print("ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 65)

print("\nREPORTS SAVED IN:")
print(REPORT_DIR)

print("\nGENERATED FILES:")
for filename in sorted(os.listdir(REPORT_DIR)):
    print("-", filename)
