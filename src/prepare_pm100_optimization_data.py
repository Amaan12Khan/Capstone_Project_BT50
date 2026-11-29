
from pathlib import Path
import sys

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent

ENERGY_FILE = (
    PROJECT_ROOT / "data" / "pm100"
    / "pm100_job_energy_candidates.csv"
)

FEATURE_FILE = (
    PROJECT_ROOT / "data" / "pm100"
    / "pm100_job_features.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT / "reports" / "optimization_v1"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


FEATURE_COLUMNS = [
    "job_id",
    "job_state",
    "start_time",
    "run_time",
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "node_power_mean",
    "node_power_max",
    "node_power_count",
]


def check_columns(df, required, filename):
    missing = [c for c in required if c not in df.columns]

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}"
        )


def safe_divide(a, b):
    return a / b.replace(0, np.nan)


def load_and_merge():

    print("\n[1/6] Checking files...")

    if not ENERGY_FILE.exists():
        raise FileNotFoundError(ENERGY_FILE)

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(FEATURE_FILE)

    print("[2/6] Loading datasets...")

    energy = pd.read_csv(ENERGY_FILE)
    features = pd.read_csv(FEATURE_FILE)

    check_columns(
        energy,
        ["job_id", "observed_energy_kwh"],
        ENERGY_FILE.name
    )

    check_columns(
        features,
        FEATURE_COLUMNS,
        FEATURE_FILE.name
    )

    print("Energy candidates:", energy.shape)
    print("Job features:", features.shape)

    # Keep only energy columns that exist.
    energy_cols = ["job_id", "observed_energy_kwh"]

    if "coverage_ratio" in energy.columns:
        energy_cols.append("coverage_ratio")

    energy = energy[energy_cols].copy()

    # Retain node_power_count from the feature dataset.
    features = features[FEATURE_COLUMNS].copy()

    if energy["job_id"].duplicated().any():
        raise ValueError("Duplicate IDs in energy candidates.")

    if features["job_id"].duplicated().any():
        raise ValueError("Duplicate IDs in feature dataset.")

    print("\n[3/6] Merging datasets...")

    df = energy.merge(
        features,
        on="job_id",
        how="inner",
        validate="one_to_one"
    )

    print("Merged dataset:", df.shape)

    df["job_state"] = (
        df["job_state"].astype(str).str.upper()
    )

    df = df[df["job_state"] == "COMPLETED"].copy()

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
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "observed_energy_kwh",
            "run_time",
            "num_nodes_alloc",
            "num_cores_alloc",
            "num_gpus_alloc",
            "mem_alloc",
            "node_power_mean",
            "node_power_count",
        ]
    ).copy()

    df = df[
        (df["run_time"] > 0)
        & (df["num_nodes_alloc"] > 0)
        & (df["observed_energy_kwh"] >= 0)
        & (df["node_power_mean"] >= 0)
        & (df["node_power_count"] > 0)
    ].copy()

    df["start_time"] = pd.to_datetime(
        df["start_time"],
        errors="coerce",
        utc=True
    )

    df = df.dropna(subset=["start_time"])

    df = df.sort_values(
        "start_time",
        kind="mergesort"
    ).reset_index(drop=True)

    print("Valid completed jobs:", len(df))

    return df


def calculate_metrics(df):

    print("\n[4/6] Calculating resource metrics...")

    df = df.copy()

    df["power_per_node_w"] = safe_divide(
        df["node_power_mean"],
        df["num_nodes_alloc"]
    )

    df["energy_per_node_kwh"] = safe_divide(
        df["observed_energy_kwh"],
        df["num_nodes_alloc"]
    )

    df["runtime_hours"] = df["run_time"] / 3600.0

    df["energy_per_node_per_hour_kw"] = safe_divide(
        df["energy_per_node_kwh"],
        df["runtime_hours"]
    )

    # IT heat-load proxy, not cooling electricity.
    df["thermal_load_proxy_kw"] = (
        df["node_power_mean"] / 1000.0
    )

    df["thermal_load_per_node_proxy_kw"] = safe_divide(
        df["thermal_load_proxy_kw"],
        df["num_nodes_alloc"]
    )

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

    df["energy_derived_power_per_node_w"] = (
        df["energy_per_node_per_hour_kw"] * 1000.0
    )

    df["power_energy_relative_difference"] = safe_divide(
        (
            df["power_per_node_w"]
            - df["energy_derived_power_per_node_w"]
        ).abs(),
        df["power_per_node_w"].abs()
    )

    df["start_hour"] = df["start_time"].dt.hour
    df["start_dayofweek"] = df["start_time"].dt.dayofweek
    df["start_month"] = df["start_time"].dt.month

    return df


def build_configuration_catalogue(df):

    print("\n[5/6] Building configuration catalogue...")

    columns = [
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc",
    ]

    catalogue = (
        df.groupby(columns, dropna=False)
        .agg(
            job_count=("job_id", "count"),
            median_runtime_seconds=("run_time", "median"),
            median_power_w=("node_power_mean", "median"),
            mean_power_w=("node_power_mean", "mean"),
            median_power_per_node_w=("power_per_node_w", "median"),
            median_energy_kwh=("observed_energy_kwh", "median"),
            median_energy_per_node_kwh=(
                "energy_per_node_kwh", "median"
            ),
            median_thermal_proxy_kw=(
                "thermal_load_proxy_kw", "median"
            ),
        )
        .reset_index()
    )

    catalogue = catalogue.sort_values(
        ["job_count", "num_nodes_alloc"],
        ascending=[False, True]
    ).reset_index(drop=True)

    catalogue.insert(
        0,
        "configuration_id",
        [f"CFG_{i:05d}" for i in range(1, len(catalogue) + 1)]
    )

    catalogue["historically_observed"] = True

    return catalogue


def build_allocation_summary(df):

    bins = [
        0, 1, 8, 16, 32, 64, 128, np.inf
    ]

    labels = [
        "1 node",
        "2-8 nodes",
        "9-16 nodes",
        "17-32 nodes",
        "33-64 nodes",
        "65-128 nodes",
        "129+ nodes",
    ]

    df = df.copy()

    df["allocation_group"] = pd.cut(
        df["num_nodes_alloc"],
        bins=bins,
        labels=labels,
        include_lowest=True
    )

    summary = (
        df.groupby(
            "allocation_group",
            observed=False
        )
        .agg(
            job_count=("job_id", "count"),
            median_nodes=("num_nodes_alloc", "median"),
            median_runtime_seconds=("run_time", "median"),
            median_power_w=("node_power_mean", "median"),
            median_power_per_node_w=("power_per_node_w", "median"),
            median_energy_kwh=("observed_energy_kwh", "median"),
            median_energy_per_node_per_hour_kw=(
                "energy_per_node_per_hour_kw", "median"
            ),
            median_thermal_proxy_kw=(
                "thermal_load_proxy_kw", "median"
            ),
        )
        .reset_index()
    )

    return df, summary


def build_readiness_summary(df, catalogue):

    metrics = {
        "valid_completed_jobs": len(df),
        "unique_resource_configurations": len(catalogue),
        "unique_node_allocations": df["num_nodes_alloc"].nunique(),
        "unique_core_allocations": df["num_cores_alloc"].nunique(),
        "unique_gpu_allocations": df["num_gpus_alloc"].nunique(),
        "median_runtime_seconds": df["run_time"].median(),
        "median_power_w": df["node_power_mean"].median(),
        "median_power_per_node_w": df["power_per_node_w"].median(),
        "median_observed_energy_kwh": df["observed_energy_kwh"].median(),
        "median_thermal_load_proxy_kw": df["thermal_load_proxy_kw"].median(),
        "missing_power_per_node": df["power_per_node_w"].isna().sum(),
        "missing_energy_per_node_per_hour": (
            df["energy_per_node_per_hour_kw"].isna().sum()
        ),
        "median_power_energy_relative_difference": (
            df["power_energy_relative_difference"].median()
        ),
        "jobs_over_24_hours": (df["run_time"] > 86400).sum(),
        "cooling_telemetry_available": False,
        "counterfactual_runtime_available": False,
    }

    return pd.DataFrame(
        list(metrics.items()),
        columns=["metric", "value"]
    )


def main():

    print("=" * 65)
    print("PM100 RESOURCE OPTIMIZATION - INPUT PREPARATION V1")
    print("=" * 65)

    try:

        df = load_and_merge()

        df = calculate_metrics(df)

        catalogue = build_configuration_catalogue(df)

        df, allocation_summary = build_allocation_summary(df)

        readiness = build_readiness_summary(
            df,
            catalogue
        )

        outputs = {
            "pm100_optimization_job_inputs.csv": df,
            "pm100_resource_configuration_catalogue.csv": catalogue,
            "pm100_optimization_allocation_summary.csv": allocation_summary,
            "pm100_optimization_readiness_summary.csv": readiness,
        }

        for filename, data in outputs.items():
            path = OUTPUT_DIR / filename
            data.to_csv(path, index=False)
            print("\nSaved:", path)

        print("\n" + "=" * 65)
        print("INPUT PREPARATION COMPLETED")
        print("=" * 65)

        print("\nValid jobs:", len(df))
        print("Unique configurations:", len(catalogue))

        print("\nAllocation summary:")
        print(allocation_summary.to_string(index=False))

        print("\nReadiness summary:")
        print(readiness.to_string(index=False))

        print("\nNo optimization or energy savings have been claimed.")

    except Exception as error:
        print("\nERROR:", error)
        sys.exit(1)


if __name__ == "__main__":
    main()
