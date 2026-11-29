
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PARQUET_FILE = ROOT / "data" / "pm100" / "job_table.parquet"
FEATURE_FILE = ROOT / "data" / "pm100" / "pm100_job_features.csv"
ANOMALY_FILE = ROOT / "reports" / "pm100_power_anomaly_results.csv"

OUTPUT_DIR = ROOT / "reports" / "temporal_validation_100"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MAX_PAIRS = 50
RUNTIME_TOLERANCE = 0.10
SAMPLE_INTERVAL_SECONDS = 20


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def find_column(df, candidates, description):

    for col in candidates:
        if col in df.columns:
            return col

    raise ValueError(
        f"Could not find {description}.\n"
        f"Available columns: {list(df.columns)}\n"
        f"Expected one of: {candidates}"
    )


def get_anomaly_labels(df):

    possible_columns = [
        "is_power_anomaly",
        "power_anomaly",
        "anomaly_label",
        "is_anomaly",
        "anomaly",
        "prediction",
        "label"
    ]

    col = find_column(
        df,
        possible_columns,
        "anomaly label"
    )

    values = df[col]

    if pd.api.types.is_bool_dtype(values):
        return values.astype(bool)

    if pd.api.types.is_numeric_dtype(values):

        unique = set(values.dropna().unique())

        # Isolation Forest convention:
        # -1 = anomaly, 1 = normal
        if unique.issubset({-1, 1}):
            return values == -1

        if unique.issubset({0, 1}):
            return values == 1

    text = values.astype(str).str.strip().str.lower()

    anomaly_values = {
        "anomaly",
        "outlier",
        "potential anomaly",
        "power anomaly",
        "true",
        "yes",
        "-1"
    }

    normal_values = {
        "normal",
        "inlier",
        "false",
        "no",
        "1",
        "0"
    }

    unknown = set(text.unique()) - (
        anomaly_values | normal_values
    )

    if unknown:
        raise ValueError(
            f"Unrecognized labels: {unknown}"
        )

    return text.isin(anomaly_values)


def calculate_temporal_features(job_id, values):

    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return {
            "job_id": job_id,
            "sample_count": 0
        }

    median = float(np.median(values))
    mean = float(np.mean(values))
    maximum = float(np.max(values))
    minimum = float(np.min(values))
    std = float(np.std(values))

    mad = float(
        np.median(np.abs(values - median))
    )

    scaled_mad = 1.4826 * mad

    q1, q3 = np.percentile(values, [25, 75])
    iqr = float(q3 - q1)

    # --------------------------------------------------------
    # Robust threshold calculation
    # --------------------------------------------------------

    if scaled_mad > 0:

        threshold_method = "MAD"
        threshold = median + 3 * scaled_mad

    elif iqr > 0:

        threshold_method = "IQR"
        threshold = q3 + 1.5 * iqr

    else:

        threshold_method = "No measurable variability"
        threshold = np.nan

    # --------------------------------------------------------
    # Spike detection
    # --------------------------------------------------------

    if np.isfinite(threshold):

        spike_mask = values > threshold

        spike_count = int(spike_mask.sum())

        spike_percentage = (
            100 * spike_count / len(values)
        )

        longest_run = 0
        current_run = 0

        for is_spike in spike_mask:

            if is_spike:
                current_run += 1
                longest_run = max(
                    longest_run,
                    current_run
                )
            else:
                current_run = 0

    else:

        spike_count = np.nan
        spike_percentage = np.nan
        longest_run = np.nan

    # --------------------------------------------------------
    # Additional robust features
    # --------------------------------------------------------

    if scaled_mad > 0:

        robust_peak_deviation = (
            (maximum - median) / scaled_mad
        )

    else:

        robust_peak_deviation = np.nan

    if median > 0:

        max_to_median_ratio = maximum / median

    else:

        max_to_median_ratio = np.nan

    return {

        "job_id": job_id,

        "sample_count": len(values),

        "mean_power_w": mean,
        "median_power_w": median,

        "std_power_w": std,

        "minimum_power_w": minimum,
        "maximum_power_w": maximum,

        "mad_w": mad,
        "iqr_w": iqr,

        "threshold_w": threshold,
        "threshold_method": threshold_method,

        "robust_peak_deviation":
            robust_peak_deviation,

        "max_to_median_ratio":
            max_to_median_ratio,

        "spike_count": spike_count,

        "spike_percentage":
            spike_percentage,

        "longest_spike_run":
            longest_run,

        "estimated_longest_run_seconds": (
            longest_run * SAMPLE_INTERVAL_SECONDS
            if np.isfinite(longest_run)
            else np.nan
        )
    }


# ============================================================
# 3. LOAD DATA
# ============================================================

print("\nLoading anomaly results...")

anomalies = pd.read_csv(ANOMALY_FILE)

features = pd.read_csv(FEATURE_FILE)

anomalies["job_id"] = (
    anomalies["job_id"].astype(str)
)

features["job_id"] = (
    features["job_id"].astype(str)
)

anomalies["is_anomaly"] = get_anomaly_labels(
    anomalies
)

runtime_col = find_column(
    features,
    ["run_time", "run_time_seconds"],
    "runtime"
)

nodes_col = find_column(
    features,
    ["num_nodes_alloc"],
    "node allocation"
)

features[runtime_col] = pd.to_numeric(
    features[runtime_col],
    errors="coerce"
)

features[nodes_col] = pd.to_numeric(
    features[nodes_col],
    errors="coerce"
)

metadata = features[
    ["job_id", runtime_col, nodes_col]
].copy()

metadata = metadata.rename(
    columns={
        runtime_col: "runtime_seconds",
        nodes_col: "num_nodes"
    }
)

results = anomalies.merge(
    metadata,
    on="job_id",
    how="inner"
)

results = results.dropna(
    subset=[
        "runtime_seconds",
        "num_nodes"
    ]
)

anomaly_jobs = results[
    results["is_anomaly"]
].copy()

normal_jobs = results[
    ~results["is_anomaly"]
].copy()

print(
    "Potential anomalies:",
    len(anomaly_jobs)
)

print(
    "Normal jobs:",
    len(normal_jobs)
)


# ============================================================
# 4. STRICT MATCHING
# SAME NODE ALLOCATION + RUNTIME WITHIN 10%
# ============================================================

print("\nPerforming strict job matching...")

score_candidates = [
    "anomaly_score",
    "power_anomaly_score",
    "score",
    "decision_score"
]

score_col = next(
    (
        col for col in score_candidates
        if col in anomaly_jobs.columns
    ),
    None
)

if score_col:

    anomaly_jobs = anomaly_jobs.sort_values(
        score_col,
        ascending=False
    )

else:

    anomaly_jobs = anomaly_jobs.sample(
        frac=1,
        random_state=42
    )

selected_normal_ids = set()

matched_rows = []

for _, anomaly in anomaly_jobs.iterrows():

    candidates = normal_jobs[
        (
            normal_jobs["num_nodes"]
            == anomaly["num_nodes"]
        )
        &
        (
            ~normal_jobs["job_id"].isin(
                selected_normal_ids
            )
        )
    ].copy()

    if candidates.empty:
        continue

    candidates["runtime_difference"] = (
        candidates["runtime_seconds"]
        - anomaly["runtime_seconds"]
    ).abs()

    candidates["relative_runtime_difference"] = (
        candidates["runtime_difference"]
        / max(
            abs(anomaly["runtime_seconds"]),
            1
        )
    )

    candidates = candidates[
        candidates["relative_runtime_difference"]
        <= RUNTIME_TOLERANCE
    ]

    if candidates.empty:
        continue

    match = candidates.sort_values(
        "relative_runtime_difference"
    ).iloc[0]

    selected_normal_ids.add(
        match["job_id"]
    )

    matched_rows.append({

        "anomaly_job_id":
            anomaly["job_id"],

        "normal_job_id":
            match["job_id"],

        "anomaly_nodes":
            anomaly["num_nodes"],

        "normal_nodes":
            match["num_nodes"],

        "anomaly_runtime":
            anomaly["runtime_seconds"],

        "normal_runtime":
            match["runtime_seconds"],

        "runtime_difference":
            match["runtime_difference"],

        "relative_runtime_difference":
            match["relative_runtime_difference"]

    })

    if len(matched_rows) >= MAX_PAIRS:
        break


matches = pd.DataFrame(matched_rows)

if matches.empty:

    raise RuntimeError(
        "No strictly matched pairs found. "
        "Consider increasing RUNTIME_TOLERANCE "
        "to 0.15 or 0.20."
    )

print(
    "\nSuccessfully matched pairs:",
    len(matches)
)

print(
    "Maximum runtime difference:",
    round(
        matches["relative_runtime_difference"].max()
        * 100,
        2
    ),
    "%"
)

print(
    "Median runtime difference:",
    round(
        matches["relative_runtime_difference"].median()
        * 100,
        2
    ),
    "%"
)

matches.to_csv(
    OUTPUT_DIR / "matched_job_pairs.csv",
    index=False
)

selected_ids = (
    set(matches["anomaly_job_id"])
    |
    set(matches["normal_job_id"])
)


# ============================================================
# 5. EXTRACT ORIGINAL POWER ARRAYS
# ============================================================

print(
    "\nExtracting original power profiles..."
)

parquet = pq.ParquetFile(
    PARQUET_FILE
)

selected_profiles = {}

for batch in parquet.iter_batches(
    batch_size=5000,
    columns=[
        "job_id",
        "node_power_consumption"
    ]
):

    batch_df = batch.to_pandas()

    for _, row in batch_df.iterrows():

        job_id = str(row["job_id"])

        if job_id not in selected_ids:
            continue

        values = row["node_power_consumption"]

        if values is not None:

            selected_profiles[job_id] = (
                np.asarray(values, dtype=float)
            )

    if len(selected_profiles) == len(selected_ids):
        break


print(
    "Profiles extracted:",
    len(selected_profiles)
)

missing_ids = selected_ids - set(
    selected_profiles.keys()
)

if missing_ids:

    print(
        "Warning: Missing profiles:",
        len(missing_ids)
    )


# ============================================================
# 6. CALCULATE TEMPORAL FEATURES
# ============================================================

print(
    "\nCalculating temporal features..."
)

temporal_rows = []

for job_id in selected_ids:

    if job_id not in selected_profiles:
        continue

    row = calculate_temporal_features(
        job_id,
        selected_profiles[job_id]
    )

    temporal_rows.append(row)


temporal = pd.DataFrame(
    temporal_rows
)

temporal["job_id"] = (
    temporal["job_id"].astype(str)
)

temporal = temporal.merge(
    results[
        [
            "job_id",
            "is_anomaly",
            "runtime_seconds",
            "num_nodes"
        ]
    ],
    on="job_id",
    how="left"
)

temporal["group"] = np.where(
    temporal["is_anomaly"],
    "Potential Power Anomaly",
    "Matched Normal"
)

temporal.to_csv(
    OUTPUT_DIR / "temporal_features_100_jobs.csv",
    index=False
)


# ============================================================
# 7. GROUP COMPARISON
# ============================================================

numeric_metrics = [

    "sample_count",

    "mean_power_w",
    "median_power_w",

    "std_power_w",

    "minimum_power_w",
    "maximum_power_w",

    "mad_w",
    "iqr_w",

    "robust_peak_deviation",
    "max_to_median_ratio",

    "spike_count",
    "spike_percentage",

    "longest_spike_run",
    "estimated_longest_run_seconds"

]

summary = temporal.groupby(
    "group"
)[numeric_metrics].agg(
    ["mean", "median", "std"]
)

summary.to_csv(
    OUTPUT_DIR / "temporal_group_comparison.csv"
)


# ============================================================
# 8. THRESHOLD METHOD SUMMARY
# ============================================================

threshold_summary = (
    temporal.groupby(
        ["group", "threshold_method"]
    )
    .size()
    .reset_index(name="job_count")
)

threshold_summary.to_csv(
    OUTPUT_DIR / "threshold_method_summary.csv",
    index=False
)


# ============================================================
# 9. PAIR COMPLETENESS AND MATCHING SUMMARY
# ============================================================

pair_summary = matches.copy()

pair_summary["runtime_difference_percentage"] = (
    pair_summary["relative_runtime_difference"] * 100
)

pair_summary.to_csv(
    OUTPUT_DIR / "matching_quality_summary.csv",
    index=False
)


# ============================================================
# 10. FINAL RESULTS
# ============================================================

print("\n" + "=" * 55)
print("TEMPORAL ANOMALY VALIDATION COMPLETE")
print("=" * 55)

print(
    "\nMatched pairs:",
    len(matches)
)

print(
    "Anomaly profiles extracted:",
    sum(
        temporal["group"]
        == "Potential Power Anomaly"
    )
)

print(
    "Normal profiles extracted:",
    sum(
        temporal["group"]
        == "Matched Normal"
    )
)

print(
    "\nMedian temporal feature comparison:"
)

comparison_metrics = [

    "median_power_w",
    "maximum_power_w",

    "std_power_w",
    "mad_w",

    "robust_peak_deviation",
    "max_to_median_ratio",

    "spike_percentage",
    "longest_spike_run"

]

for group, group_df in temporal.groupby("group"):

    print("\n", group)

    for metric in comparison_metrics:

        value = group_df[metric].median()

        print(
            f"{metric}: {value:.4f}"
            if pd.notna(value)
            else f"{metric}: NaN"
        )


print("\nThreshold method distribution:")

print(
    threshold_summary.to_string(index=False)
)

print("\nRuntime matching quality:")

print(
    "Mean difference (%):",
    round(
        matches["relative_runtime_difference"].mean()
        * 100,
        2
    )
)

print(
    "Maximum difference (%):",
    round(
        matches["relative_runtime_difference"].max()
        * 100,
        2
    )
)

print("\nOutput directory:")

print(OUTPUT_DIR)

print("\nGenerated files:")
print("1. matched_job_pairs.csv")
print("2. temporal_features_100_jobs.csv")
print("3. temporal_group_comparison.csv")
print("4. threshold_method_summary.csv")
print("5. matching_quality_summary.csv")

print("\nExperiment finished successfully.")
