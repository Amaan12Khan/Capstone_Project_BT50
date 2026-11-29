
from pathlib import Path
import pandas as pd
import numpy as np
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = ROOT / "data" / "pm100" / "job_table.parquet"
OUTPUT_DIR = ROOT / "reports" / "pm100_scheduling_feature_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Only inspect scheduling and job-description columns.
COLUMNS = [
    "job_id",
    "job_state",
    "submit_time",
    "eligible_time",
    "start_time",
    "end_time",
    "num_cores_req",
    "num_cores_alloc",
    "num_nodes_req",
    "num_nodes_alloc",
    "num_gpus_req",
    "num_gpus_alloc",
    "mem_req",
    "mem_alloc",
    "cores_per_task",
    "num_tasks",
    "threads_per_core",
    "priority",
    "partition",
    "qos",
    "time_limit",
    "run_time",
]

print("=" * 65)
print("PM100 SCHEDULING FEATURE AUDIT")
print("=" * 65)

# Read only selected columns; do not load power arrays.
table = pq.read_table(
    INPUT_FILE,
    columns=COLUMNS
)

df = table.to_pandas()

print("\nDataset shape:", df.shape)

# --------------------------------------------------
# 1. Missing values
# --------------------------------------------------

missing = pd.DataFrame({
    "column": df.columns,
    "missing_count": df.isna().sum().values,
    "missing_percentage": (
        df.isna().mean().values * 100
    )
})

missing.to_csv(
    OUTPUT_DIR / "feature_missingness.csv",
    index=False
)

print("\nMISSING VALUE SUMMARY")
print(
    missing.sort_values(
        "missing_percentage",
        ascending=False
    ).to_string(index=False)
)

# --------------------------------------------------
# 2. Numeric feature statistics
# --------------------------------------------------

numeric_columns = [
    "num_cores_req",
    "num_cores_alloc",
    "num_nodes_req",
    "num_nodes_alloc",
    "num_gpus_req",
    "num_gpus_alloc",
    "mem_req",
    "mem_alloc",
    "cores_per_task",
    "num_tasks",
    "threads_per_core",
    "priority",
    "time_limit",
    "run_time",
]

numeric_summary = (
    df[numeric_columns]
    .describe(percentiles=[0.25, 0.50, 0.75, 0.95, 0.99])
    .T
)

numeric_summary.to_csv(
    OUTPUT_DIR / "numeric_feature_summary.csv"
)

print("\nNUMERIC FEATURE SUMMARY")
print(numeric_summary.to_string())

# --------------------------------------------------
# 3. Categorical distributions
# --------------------------------------------------

for col in ["job_state", "partition", "qos"]:

    counts = (
        df[col]
        .fillna("MISSING")
        .astype(str)
        .value_counts()
        .head(30)
        .rename_axis(col)
        .reset_index(name="count")
    )

    counts.to_csv(
        OUTPUT_DIR / f"{col}_distribution.csv",
        index=False
    )

    print(f"\n{col.upper()} DISTRIBUTION")
    print(counts.to_string(index=False))

# --------------------------------------------------
# 4. Requested versus allocated resources
# --------------------------------------------------

resource_pairs = [
    ("num_cores_req", "num_cores_alloc"),
    ("num_nodes_req", "num_nodes_alloc"),
    ("num_gpus_req", "num_gpus_alloc"),
    ("mem_req", "mem_alloc"),
]

resource_results = []

for requested, allocated in resource_pairs:

    valid = df[[requested, allocated]].dropna()

    if valid.empty:
        continue

    req = valid[requested]
    alloc = valid[allocated]

    resource_results.append({
        "requested_feature": requested,
        "allocated_feature": allocated,
        "valid_jobs": len(valid),
        "allocated_less_than_requested": int(
            (alloc < req).sum()
        ),
        "allocated_equal_requested": int(
            (alloc == req).sum()
        ),
        "allocated_greater_than_requested": int(
            (alloc > req).sum()
        ),
    })

resource_comparison = pd.DataFrame(resource_results)

resource_comparison.to_csv(
    OUTPUT_DIR / "requested_vs_allocated.csv",
    index=False
)

print("\nREQUESTED VS ALLOCATED")
print(resource_comparison.to_string(index=False))

# --------------------------------------------------
# 5. Submission, eligibility and start-time delays
# --------------------------------------------------

for col in ["submit_time", "eligible_time", "start_time", "end_time"]:
    df[col] = pd.to_datetime(
        df[col],
        utc=True,
        errors="coerce"
    )

df["submission_to_eligible_seconds"] = (
    df["eligible_time"] - df["submit_time"]
).dt.total_seconds()

df["eligible_to_start_seconds"] = (
    df["start_time"] - df["eligible_time"]
).dt.total_seconds()

df["submission_to_start_seconds"] = (
    df["start_time"] - df["submit_time"]
).dt.total_seconds()

delay_columns = [
    "submission_to_eligible_seconds",
    "eligible_to_start_seconds",
    "submission_to_start_seconds",
]

delay_summary = (
    df[delay_columns]
    .describe(
        percentiles=[0.25, 0.50, 0.75, 0.95, 0.99]
    )
    .T
)

delay_summary.to_csv(
    OUTPUT_DIR / "scheduling_delay_summary.csv"
)

print("\nSCHEDULING DELAY SUMMARY (SECONDS)")
print(delay_summary.to_string())

# --------------------------------------------------
# 6. Validity checks
# --------------------------------------------------

checks = {
    "negative_runtime": int(
        (df["run_time"] < 0).sum()
    ),
    "negative_time_limit": int(
        (df["time_limit"] < 0).sum()
    ),
    "negative_submission_to_start": int(
        (df["submission_to_start_seconds"] < 0).sum()
    ),
    "negative_eligible_to_start": int(
        (df["eligible_to_start_seconds"] < 0).sum()
    ),
    "missing_submit_time": int(
        df["submit_time"].isna().sum()
    ),
    "missing_eligible_time": int(
        df["eligible_time"].isna().sum()
    ),
}

validity = pd.DataFrame(
    list(checks.items()),
    columns=["check", "count"]
)

validity.to_csv(
    OUTPUT_DIR / "data_validity_checks.csv",
    index=False
)

print("\nDATA VALIDITY CHECKS")
print(validity.to_string(index=False))

print("\nAll audit files saved to:")
print(OUTPUT_DIR)

print("\nScheduling feature audit completed.")
