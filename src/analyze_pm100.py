
from pathlib import Path
import ast
import numpy as np
import pandas as pd


# --------------------------------------------------
# 1. LOAD DATASET
# --------------------------------------------------

DATA_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "pm100"
    / "job_table.parquet"
)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"\nDataset not found:\n{DATA_PATH}\n"
        "Place job_table.parquet inside data/pm100/."
    )

print("Loading PM100 dataset...")
df = pd.read_parquet(DATA_PATH)

POWER_COLS = [
    "node_power_consumption",
    "cpu_power_consumption",
    "mem_power_consumption",
]

print("\nDataset loaded successfully.")


# --------------------------------------------------
# 2. HELPER FUNCTION
# --------------------------------------------------

def to_list(value):
    """Convert NumPy arrays, lists, tuples or list strings to lists."""

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, (list, tuple)):
        return list(value)

    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, (list, tuple)):
                return list(parsed)

        except (ValueError, SyntaxError):
            pass

    return []


# --------------------------------------------------
# 3. DATASET SIZE AND JOB IDENTIFIERS
# --------------------------------------------------

print("\n" + "=" * 65)
print("1. DATASET SIZE AND JOB IDENTIFIERS")
print("=" * 65)

print("Rows:", len(df))
print("Columns:", len(df.columns))
print("Unique job IDs:", df["job_id"].nunique())
print("Duplicate job IDs:", df["job_id"].duplicated().sum())

print(
    "Date range:",
    df["start_time"].min(),
    "to",
    df["end_time"].max(),
)

print("\nColumn names:")
print(df.columns.tolist())


# --------------------------------------------------
# 4. JOB STATUS COUNTS
# --------------------------------------------------

print("\n" + "=" * 65)
print("2. JOB STATUS COUNTS")
print("=" * 65)

print(df["job_state"].value_counts(dropna=False).to_string())


# --------------------------------------------------
# 5. POWER ARRAY STRUCTURE
# --------------------------------------------------

print("\n" + "=" * 65)
print("3. POWER ARRAY STRUCTURE")
print("=" * 65)

power_lists = {}

for col in POWER_COLS:
    print(f"\n--- {col} ---")

    # Convert the stored power data into Python lists.
    values = df[col].apply(to_list)
    power_lists[col] = values

    lengths = values.apply(len)

    print("Original data type:", type(df[col].iloc[0]))
    print("Empty arrays:", int((lengths == 0).sum()))
    print("Non-empty arrays:", int((lengths > 0).sum()))

    print("\nArray length summary:")
    print(lengths.describe().to_string())

    print("\nTen most common array lengths:")
    print(lengths.value_counts().head(10).to_string())

    nonempty = values[lengths > 0]

    if not nonempty.empty:
        example = nonempty.iloc[0]

        print("\nFirst non-empty array (first 10 values):")
        print(example[:10])

        numeric = pd.to_numeric(
            pd.Series(example),
            errors="coerce",
        ).dropna()

        if not numeric.empty:
            print("Example minimum:", numeric.min())
            print("Example maximum:", numeric.max())
            print("Example mean:", numeric.mean())

    else:
        print("WARNING: No non-empty arrays detected.")


# --------------------------------------------------
# 6. CHECK NUMERIC VALUES IN POWER ARRAYS
# --------------------------------------------------

print("\n" + "=" * 65)
print("4. POWER VALUE VALIDATION")
print("=" * 65)

for col in POWER_COLS:
    all_values = []

    for arr in power_lists[col]:
        if arr:
            numeric = pd.to_numeric(
                pd.Series(arr),
                errors="coerce",
            )
            all_values.extend(numeric.dropna().tolist())

    print(f"\n--- {col} ---")

    if all_values:
        power_series = pd.Series(all_values, dtype="float64")

        print("Total numeric readings:", len(power_series))
        print("Minimum:", power_series.min())
        print("Maximum:", power_series.max())
        print("Mean:", power_series.mean())
        print("Median:", power_series.median())
        print("Missing/non-numeric readings:", len(power_series) - power_series.notna().sum())
        print("\nReading quantiles:")
        print(
            power_series.quantile(
                [0, 0.25, 0.5, 0.75, 0.95, 0.99, 1]
            ).to_string()
        )

    else:
        print("No numeric power readings found.")


# --------------------------------------------------
# 7. JOB DURATION VALIDATION
# --------------------------------------------------

print("\n" + "=" * 65)
print("5. JOB DURATION VALIDATION")
print("=" * 65)

duration_seconds = (
    df["end_time"] - df["start_time"]
).dt.total_seconds()

duration_difference = (
    duration_seconds - df["run_time"]
).abs()

print("\nTimestamp-derived duration summary:")
print(duration_seconds.describe().to_string())

print("\nAbsolute difference from run_time:")
print(duration_difference.describe().to_string())

print(
    "\nRows where duration differs from run_time:",
    int((duration_difference > 0).sum()),
)


# --------------------------------------------------
# 8. RESOURCE ALLOCATION SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("6. RESOURCE ALLOCATION SUMMARY")
print("=" * 65)

resource_cols = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "run_time",
]

print(df[resource_cols].describe().round(2).to_string())


# --------------------------------------------------
# 9. JOB STATUS AND POWER ARRAY CHECK
# --------------------------------------------------

print("\n" + "=" * 65)
print("7. POWER ARRAY AVAILABILITY BY JOB STATUS")
print("=" * 65)

status_summary = pd.DataFrame(index=df["job_state"].unique())

for col in POWER_COLS:
    nonempty = power_lists[col].apply(len).gt(0)

    temporary = pd.DataFrame({
        "job_state": df["job_state"],
        "has_power_data": nonempty,
    })

    summary = temporary.groupby("job_state")["has_power_data"].agg(
        ["count", "sum", "mean"]
    )

    summary = summary.rename(columns={
        "count": "total_jobs",
        "sum": "jobs_with_power_data",
        "mean": "fraction_with_power_data",
    })

    print(f"\n{col}:")
    print(summary.to_string())


# --------------------------------------------------
# 10. FINISH
# --------------------------------------------------

print("\n" + "=" * 65)
print("ANALYSIS COMPLETE")
print("=" * 65)
print("No source data has been modified.")
