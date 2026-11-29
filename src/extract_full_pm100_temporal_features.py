
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

PARQUET_FILE = (
    ROOT / "data" / "pm100" / "job_table.parquet"
)

ENERGY_RESULTS_FILE = (
    ROOT / "reports" /
    "pm100_energy_anomaly_results.csv"
)

FEATURE_FILE = (
    ROOT / "data" / "pm100" /
    "pm100_job_features.csv"
)

OUTPUT_DIR = (
    ROOT / "reports" / "full_temporal_features"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = (
    OUTPUT_DIR / "pm100_temporal_features_all.csv"
)

SAMPLE_INTERVAL_SECONDS = 20
BATCH_SIZE = 5000

# ============================================================
# 2. TEMPORAL FEATURE CALCULATION
# ============================================================

def calculate_temporal_features(job_id, values):

    values = np.asarray(values, dtype=np.float64)

    values = values[np.isfinite(values)]

    if len(values) == 0:
        return None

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
    # Robust threshold
    # --------------------------------------------------------

    if scaled_mad > 0:

        threshold_method = "MAD"

        threshold = (
            median + 3 * scaled_mad
        )

    elif iqr > 0:

        threshold_method = "IQR"

        threshold = (
            q3 + 1.5 * iqr
        )

    else:

        threshold_method = (
            "No measurable variability"
        )

        threshold = np.nan

    # --------------------------------------------------------
    # Spike detection
    # --------------------------------------------------------

    if np.isfinite(threshold):

        spike_mask = values > threshold

        spike_count = int(
            np.sum(spike_mask)
        )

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
    # Additional temporal characteristics
    # --------------------------------------------------------

    if scaled_mad > 0:

        robust_peak_deviation = (
            (maximum - median) / scaled_mad
        )

    else:

        robust_peak_deviation = np.nan

    if median > 0:

        max_to_median_ratio = (
            maximum / median
        )

    else:

        max_to_median_ratio = np.nan

    return {

        "job_id": str(job_id),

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
# 3. LOAD ENERGY CANDIDATE JOB IDS
# ============================================================

print("\nLoading PM100 energy candidate jobs...")

energy_df = pd.read_csv(
    ENERGY_RESULTS_FILE,
    usecols=["job_id"]
)

energy_df["job_id"] = (
    energy_df["job_id"].astype(str)
)

candidate_ids = set(
    energy_df["job_id"].unique()
)

print(
    "Unique candidate jobs:",
    len(candidate_ids)
)

if not candidate_ids:

    raise RuntimeError(
        "No candidate job IDs found."
    )


# ============================================================
# 4. READ ORIGINAL PARQUET IN BATCHES
# ============================================================

print("\nOpening original PM100 Parquet file...")

parquet = pq.ParquetFile(
    PARQUET_FILE
)

total_batches = (
    parquet.metadata.num_row_groups
)

print(
    "Parquet row groups:",
    total_batches
)

print(
    "Processing batch size:",
    BATCH_SIZE
)

temporal_rows = []

processed_jobs = 0
matched_jobs = 0
empty_profiles = 0

# Avoid processing duplicate job IDs.

processed_ids = set()

# ------------------------------------------------------------
# Batch extraction
# ------------------------------------------------------------

for batch_number, batch in enumerate(
    parquet.iter_batches(
        batch_size=BATCH_SIZE,
        columns=[
            "job_id",
            "node_power_consumption"
        ]
    ),
    start=1
):

    batch_df = batch.to_pandas()

    for _, row in batch_df.iterrows():

        job_id = str(row["job_id"])

        if job_id not in candidate_ids:
            continue

        if job_id in processed_ids:
            continue

        processed_ids.add(job_id)

        matched_jobs += 1

        values = row[
            "node_power_consumption"
        ]

        if values is None:

            empty_profiles += 1
            continue

        features = calculate_temporal_features(
            job_id,
            values
        )

        if features is None:

            empty_profiles += 1
            continue

        temporal_rows.append(features)

        processed_jobs += 1

    # --------------------------------------------------------
    # Progress report
    # --------------------------------------------------------

    if batch_number % 5 == 0:

        print(
            f"Batch {batch_number}: "
            f"matched={matched_jobs}, "
            f"processed={processed_jobs}"
        )

    # --------------------------------------------------------
    # Stop when every candidate has been found
    # --------------------------------------------------------

    if len(processed_ids) >= len(candidate_ids):

        print(
            "\nAll candidate job IDs located."
        )

        break


# ============================================================
# 5. CREATE TEMPORAL DATAFRAME
# ============================================================

print("\nCreating temporal feature dataset...")

temporal_df = pd.DataFrame(
    temporal_rows
)

if temporal_df.empty:

    raise RuntimeError(
        "No temporal features were extracted."
    )

# Ensure unique job IDs.

temporal_df = temporal_df.drop_duplicates(
    subset=["job_id"]
)

# ============================================================
# 6. MERGE JOB METADATA
# ============================================================

print("\nAdding job metadata...")

metadata = pd.read_csv(
    FEATURE_FILE,
    usecols=[
        "job_id",
        "job_state",
        "start_time",
        "run_time",
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc"
    ]
)

metadata["job_id"] = (
    metadata["job_id"].astype(str)
)

temporal_df = temporal_df.merge(
    metadata,
    on="job_id",
    how="left",
    validate="one_to_one"
)

# Add energy and anomaly information.

energy_info = pd.read_csv(
    ENERGY_RESULTS_FILE
)

energy_info["job_id"] = (
    energy_info["job_id"].astype(str)
)

additional_columns = [
    "job_id",
    "observed_energy_kwh",
    "anomaly_score",
    "anomaly_label",
    "anomaly_status"
]

additional_columns = [
    col for col in additional_columns
    if col in energy_info.columns
]

temporal_df = temporal_df.merge(
    energy_info[additional_columns],
    on="job_id",
    how="left",
    validate="one_to_one"
)


# ============================================================
# 7. SAVE RESULTS
# ============================================================

temporal_df = temporal_df.sort_values(
    "job_id"
).reset_index(drop=True)

temporal_df.to_csv(
    OUTPUT_FILE,
    index=False
)


# ============================================================
# 8. SUMMARY
# ============================================================

print("\n" + "=" * 65)

print(
    "FULL PM100 TEMPORAL FEATURE EXTRACTION COMPLETE"
)

print("=" * 65)

print(
    "\nCandidate jobs:",
    len(candidate_ids)
)

print(
    "Jobs located:",
    matched_jobs
)

print(
    "Profiles processed:",
    processed_jobs
)

print(
    "Empty or invalid profiles:",
    empty_profiles
)

print(
    "Candidate jobs not located:",
    len(candidate_ids) - len(processed_ids)
)

print(
    "\nFinal dataset shape:",
    temporal_df.shape
)

print("\nThreshold method distribution:")

print(
    temporal_df["threshold_method"]
    .value_counts(dropna=False)
    .to_string()
)

print("\nTemporal feature summary:")

summary_columns = [
    "std_power_w",
    "mad_w",
    "max_to_median_ratio",
    "spike_percentage",
    "maximum_power_w"
]

print(
    temporal_df[summary_columns]
    .describe()
    .round(3)
    .to_string()
)

print("\nSaved file:")

print(OUTPUT_FILE)

print("\nExtraction finished successfully.")
