
import os
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

# ==========================================================
# 1. PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "pm100")

REPORT_DIR = os.path.join(
    BASE_DIR, "reports", "resource_efficiency_v1"
)

os.makedirs(REPORT_DIR, exist_ok=True)

ENERGY_PATH = os.path.join(
    DATA_DIR, "pm100_job_energy_candidates.csv"
)

FEATURE_PATH = os.path.join(
    DATA_DIR, "pm100_job_features.csv"
)

PREDICTION_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "high_power_feature_engineering_v1",
    "feature_engineering_predictions.csv"
)

# ==========================================================
# 2. HELPER FUNCTIONS
# ==========================================================

def require_columns(data, columns, filename):

    missing = [
        col for col in columns
        if col not in data.columns
    ]

    if missing:
        raise ValueError(
            f"{filename} is missing required columns: {missing}"
        )


def safe_divide(numerator, denominator):

    denominator = denominator.replace(0, np.nan)

    return numerator / denominator


def robust_group_score(series):

    median = series.median()
    mad = (series - median).abs().median()

    if pd.isna(mad) or mad == 0:

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            return pd.Series(
                np.zeros(len(series)),
                index=series.index
            )

        return (series - median) / (iqr / 1.349)

    return (series - median) / (1.4826 * mad)


def save_table(data, filename):

    path = os.path.join(REPORT_DIR, filename)

    data.to_csv(path, index=False)

    print("Saved:", filename)


# ==========================================================
# 3. LOAD DATA
# ==========================================================

print("=" * 75)
print("RESOURCE EFFICIENCY ANALYSIS V1")
print("=" * 75)

for path in [
    ENERGY_PATH,
    FEATURE_PATH,
    PREDICTION_PATH
]:

    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Required file not found: {path}"
        )

energy = pd.read_csv(ENERGY_PATH)
features = pd.read_csv(FEATURE_PATH)
predictions = pd.read_csv(PREDICTION_PATH)

print("\nENERGY DATA SHAPE:", energy.shape)
print("FEATURE DATA SHAPE:", features.shape)
print("PREDICTION DATA SHAPE:", predictions.shape)

# ==========================================================
# 4. VALIDATE COLUMNS
# ==========================================================

require_columns(
    energy,
    ["job_id", "observed_energy_kwh"],
    "pm100_job_energy_candidates.csv"
)

require_columns(
    features,
    [
        "job_id",
        "run_time",
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc",
        "node_power_mean",
        "node_power_max"
    ],
    "pm100_job_features.csv"
)

require_columns(
    predictions,
    [
        "job_id",
        "global_baseline_prediction_w"
    ],
    "feature_engineering_predictions.csv"
)

# ==========================================================
# 5. PREPARE AND MERGE DATA
# ==========================================================

energy = energy[
    [
        "job_id",
        "observed_energy_kwh"
    ]
].copy()

features = features[
    [
        "job_id",
        "run_time",
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc",
        "node_power_mean",
        "node_power_max",
        "node_power_count"
    ]
].copy()

prediction_column = "global_baseline_prediction_w"

predictions = predictions[
    [
        "job_id",
        prediction_column
    ]
].copy()

for data in [energy, features, predictions]:

    data["job_id"] = data["job_id"].astype(str)

    if data["job_id"].duplicated().any():
        raise ValueError(
            "Duplicate job IDs found in an input dataset."
        )

df = energy.merge(
    features,
    on="job_id",
    how="inner",
    validate="one_to_one"
)

df = df.merge(
    predictions,
    on="job_id",
    how="left",
    validate="one_to_one"
)

print("\nMERGED DATA SHAPE:", df.shape)

print(
    "Jobs with missing model predictions:",
    int(df[prediction_column].isna().sum())
)

# ==========================================================
# 6. CLEAN NUMERIC DATA
# ==========================================================

numeric_columns = [
    "observed_energy_kwh",
    "run_time",
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "node_power_mean",
    "node_power_max",
    "node_power_count",
    prediction_column
]

for col in numeric_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df = df.replace(
    [np.inf, -np.inf],
    np.nan
)

df = df.dropna(
    subset=[
        "observed_energy_kwh",
        "run_time",
        "num_nodes_alloc",
        "num_cores_alloc",
        "node_power_mean"
    ]
).copy()

df = df[
    (df["observed_energy_kwh"] >= 0) &
    (df["run_time"] > 0) &
    (df["num_nodes_alloc"] > 0) &
    (df["node_power_mean"] >= 0)
].copy()

print("\nVALID ANALYSIS JOBS:", len(df))

# ==========================================================
# 7. RESOURCE EFFICIENCY FEATURES
# ==========================================================

# Energy per allocated node.
df["energy_per_node_kwh"] = safe_divide(
    df["observed_energy_kwh"],
    df["num_nodes_alloc"]
)

# Average power per allocated node.
df["power_per_node_w"] = safe_divide(
    df["node_power_mean"],
    df["num_nodes_alloc"]
)

# Maximum power per allocated node.
df["max_power_per_node_w"] = safe_divide(
    df["node_power_max"],
    df["num_nodes_alloc"]
)

# Resource allocation ratios.
df["cores_per_node"] = safe_divide(
    df["num_cores_alloc"],
    df["num_nodes_alloc"]
)

df["gpus_per_node"] = safe_divide(
    df["num_gpus_alloc"],
    df["num_nodes_alloc"]
)

df["memory_per_node"] = safe_divide(
    df["mem_alloc"],
    df["num_nodes_alloc"]
)

df["memory_per_core"] = safe_divide(
    df["mem_alloc"],
    df["num_cores_alloc"]
)

# Estimated energy based on average job power and runtime.
# This is separate from observed-sample energy.
df["runtime_energy_estimate_kwh"] = (
    df["node_power_mean"] *
    df["run_time"] / 3600000
)

# Difference between measured-sample energy and runtime estimate.
df["energy_estimate_difference_kwh"] = (
    df["observed_energy_kwh"] -
    df["runtime_energy_estimate_kwh"]
)

# Prediction error.
df["prediction_error_w"] = (
    df["node_power_mean"] -
    df[prediction_column]
)

df["absolute_prediction_error_w"] = (
    df["prediction_error_w"].abs()
)

# ==========================================================
# 8. SAVE COMPLETE RESOURCE ANALYSIS
# ==========================================================

save_table(
    df,
    "resource_efficiency_job_analysis.csv"
)

# ==========================================================
# 9. OVERALL RESOURCE SUMMARY
# ==========================================================

summary_columns = [
    "observed_energy_kwh",
    "energy_per_node_kwh",
    "node_power_mean",
    "power_per_node_w",
    "node_power_max",
    "max_power_per_node_w",
    "run_time",
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "runtime_energy_estimate_kwh",
    "absolute_prediction_error_w"
]

summary = df[summary_columns].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
).T.reset_index()

summary = summary.rename(
    columns={"index": "Metric"}
)

print("\n" + "=" * 75)
print("OVERALL RESOURCE SUMMARY")
print("=" * 75)

print(
    summary.round(4).to_string(index=False)
)

save_table(
    summary,
    "overall_resource_summary.csv"
)

# ==========================================================
# 10. RESOURCE ALLOCATION GROUP ANALYSIS
# ==========================================================

allocation_summary = (
    df.groupby("num_nodes_alloc")
    .agg(
        jobs=("job_id", "count"),
        mean_runtime_seconds=("run_time", "mean"),
        median_runtime_seconds=("run_time", "median"),
        mean_energy_kwh=("observed_energy_kwh", "mean"),
        median_energy_kwh=("observed_energy_kwh", "median"),
        mean_energy_per_node_kwh=("energy_per_node_kwh", "mean"),
        median_energy_per_node_kwh=("energy_per_node_kwh", "median"),
        mean_power_w=("node_power_mean", "mean"),
        median_power_w=("node_power_mean", "median"),
        mean_power_per_node_w=("power_per_node_w", "mean"),
        median_power_per_node_w=("power_per_node_w", "median"),
        mean_cores=("num_cores_alloc", "mean"),
        mean_gpus=("num_gpus_alloc", "mean"),
        mean_memory=("mem_alloc", "mean")
    )
    .reset_index()
)

allocation_summary = allocation_summary.sort_values(
    "num_nodes_alloc"
)

print("\n" + "=" * 75)
print("NODE ALLOCATION SUMMARY")
print("=" * 75)

print(
    allocation_summary.head(30).round(4).to_string(index=False)
)

save_table(
    allocation_summary,
    "resource_allocation_summary.csv"
)

# ==========================================================
# 11. RESOURCE INTENSITY ANALYSIS
# ==========================================================

resource_correlations = []

resource_features = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "run_time",
    "cores_per_node",
    "gpus_per_node",
    "memory_per_node",
    "memory_per_core"
]

target_features = [
    "observed_energy_kwh",
    "energy_per_node_kwh",
    "node_power_mean",
    "power_per_node_w",
    "node_power_max"
]

for feature in resource_features:

    for target in target_features:

        valid = df[
            [feature, target]
        ].dropna()

        if len(valid) < 3:
            continue

        resource_correlations.append({
            "Resource_Feature": feature,
            "Target_Metric": target,
            "Spearman_Correlation": valid.corr(
                method="spearman"
            ).iloc[0, 1],
            "Pearson_Correlation": valid.corr(
                method="pearson"
            ).iloc[0, 1],
            "Jobs": len(valid)
        })

correlations = pd.DataFrame(
    resource_correlations
)

correlations = correlations.sort_values(
    "Spearman_Correlation",
    ascending=False,
    key=lambda x: x.abs()
)

print("\n" + "=" * 75)
print("RESOURCE CORRELATION ANALYSIS")
print("=" * 75)

print(
    correlations.head(30).round(4).to_string(index=False)
)

save_table(
    correlations,
    "resource_correlations.csv"
)

# ==========================================================
# 12. POWER AND ENERGY BY NODE ALLOCATION GROUP
# ==========================================================

allocation_bins = [
    0, 1, 8, 16, 32, 64, 128, 256
]

allocation_labels = [
    "1 node",
    "2-8 nodes",
    "9-16 nodes",
    "17-32 nodes",
    "33-64 nodes",
    "65-128 nodes",
    "129-256 nodes"
]

df["allocation_group"] = pd.cut(
    df["num_nodes_alloc"],
    bins=allocation_bins,
    labels=allocation_labels,
    include_lowest=True
)

group_summary = (
    df.groupby(
        "allocation_group",
        observed=False
    )
    .agg(
        jobs=("job_id", "count"),
        median_runtime=("run_time", "median"),
        median_energy_kwh=("observed_energy_kwh", "median"),
        median_energy_per_node_kwh=("energy_per_node_kwh", "median"),
        median_power_w=("node_power_mean", "median"),
        median_power_per_node_w=("power_per_node_w", "median"),
        median_cores=("num_cores_alloc", "median"),
        median_gpus=("num_gpus_alloc", "median")
    )
    .reset_index()
)

print("\n" + "=" * 75)
print("ALLOCATION GROUP COMPARISON")
print("=" * 75)

print(
    group_summary.round(4).to_string(index=False)
)

save_table(
    group_summary,
    "allocation_group_comparison.csv"
)

# ==========================================================
# 13. COMPARABLE JOB ANOMALY ANALYSIS
# ==========================================================

# Compare jobs only within the same node allocation.
# Scores are descriptive outlier scores, not fault labels.

df["energy_per_node_robust_score"] = (
    df.groupby("num_nodes_alloc")[
        "energy_per_node_kwh"
    ].transform(robust_group_score)
)

df["power_per_node_robust_score"] = (
    df.groupby("num_nodes_alloc")[
        "power_per_node_w"
    ].transform(robust_group_score)
)

df["resource_efficiency_score"] = (
    df[
        [
            "energy_per_node_robust_score",
            "power_per_node_robust_score"
        ]
    ].mean(axis=1)
)

df["potential_resource_outlier"] = (
    df["resource_efficiency_score"] >= 3.5
)

potential_outliers = df[
    df["potential_resource_outlier"]
].copy()

potential_outliers = potential_outliers.sort_values(
    "resource_efficiency_score",
    ascending=False
)

outlier_columns = [
    "job_id",
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "run_time",
    "observed_energy_kwh",
    "energy_per_node_kwh",
    "node_power_mean",
    "power_per_node_w",
    "energy_per_node_robust_score",
    "power_per_node_robust_score",
    "resource_efficiency_score",
    "absolute_prediction_error_w"
]

save_table(
    potential_outliers[outlier_columns],
    "potential_resource_outliers.csv"
)

print("\nPOTENTIAL RESOURCE OUTLIERS:")
print(len(potential_outliers))

# ==========================================================
# 14. TOP JOBS BY ENERGY PER NODE
# ==========================================================

top_energy = df.sort_values(
    "energy_per_node_kwh",
    ascending=False
).head(100)

save_table(
    top_energy[outlier_columns],
    "top_100_energy_per_node_jobs.csv"
)

# ==========================================================
# 15. TOP JOBS BY POWER PER NODE
# ==========================================================

top_power = df.sort_values(
    "power_per_node_w",
    ascending=False
).head(100)

save_table(
    top_power[outlier_columns],
    "top_100_power_per_node_jobs.csv"
)

# ==========================================================
# 16. PREDICTION ERROR BY ALLOCATION GROUP
# ==========================================================

prediction_error_summary = (
    df.groupby("allocation_group", observed=False)
    .agg(
        jobs=("job_id", "count"),
        mean_absolute_error_w=(
            "absolute_prediction_error_w", "mean"
        ),
        median_absolute_error_w=(
            "absolute_prediction_error_w", "median"
        ),
        mean_signed_error_w=(
            "prediction_error_w", "mean"
        )
    )
    .reset_index()
)

print("\n" + "=" * 75)
print("POWER PREDICTION ERROR BY ALLOCATION")
print("=" * 75)

print(
    prediction_error_summary.round(4).to_string(index=False)
)

save_table(
    prediction_error_summary,
    "prediction_error_by_allocation.csv"
)

# ==========================================================
# 17. FINAL SUMMARY
# ==========================================================

final_summary = pd.DataFrame({
    "Metric": [
        "Total_Analyzed_Jobs",
        "Mean_Observed_Energy_kWh",
        "Median_Observed_Energy_kWh",
        "Mean_Energy_Per_Node_kWh",
        "Median_Energy_Per_Node_kWh",
        "Mean_Power_Per_Node_W",
        "Potential_Resource_Outliers",
        "Potential_Outlier_Percentage",
        "Jobs_With_Model_Predictions"
    ],
    "Value": [
        len(df),
        df["observed_energy_kwh"].mean(),
        df["observed_energy_kwh"].median(),
        df["energy_per_node_kwh"].mean(),
        df["energy_per_node_kwh"].median(),
        df["power_per_node_w"].mean(),
        len(potential_outliers),
        len(potential_outliers) / len(df) * 100,
        int(df[prediction_column].notna().sum())
    ]
})

print("\n" + "=" * 75)
print("FINAL RESOURCE EFFICIENCY SUMMARY")
print("=" * 75)

print(
    final_summary.round(4).to_string(index=False)
)

save_table(
    final_summary,
    "resource_efficiency_summary.csv"
)

# ==========================================================
# 18. COMPLETION
# ==========================================================

print("\n" + "=" * 75)
print("RESOURCE EFFICIENCY ANALYSIS V1 COMPLETED")
print("=" * 75)

print("\nREPORT DIRECTORY:")
print(REPORT_DIR)

print("\nGENERATED FILES:")

for filename in sorted(os.listdir(REPORT_DIR)):
    print("-", filename)
