
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "reports" / "optimization_v1"
    / "pm100_optimization_job_inputs.csv"
)

TRAIN_FILE = (
    ROOT / "data" / "pm100"
    / "power_training_data_v2.csv"
)

MODEL_FILE = (
    ROOT / "models"
    / "best_power_model_v2.pkl"
)

OUTPUT_DIR = (
    ROOT / "reports"
    / "resource_optimization_v1"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RESOURCE_COLUMNS = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
]

TIME_COLUMNS = [
    "start_hour",
    "start_dayofweek",
    "start_month",
]

FEATURE_COLUMNS = RESOURCE_COLUMNS + TIME_COLUMNS

MIN_CONFIG_SUPPORT = 20

RANDOM_SEED = 42


# ============================================================
# 2. FILE AND COLUMN VALIDATION
# ============================================================

def check_files():

    required_files = [
        INPUT_FILE,
        TRAIN_FILE,
        MODEL_FILE,
    ]

    for path in required_files:

        if not path.exists():
            raise FileNotFoundError(
                f"Required file not found: {path}"
            )


def check_columns(df, columns, name):

    missing = [
        col for col in columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"{name} is missing columns: {missing}"
        )


# ============================================================
# 3. LOAD DATA
# ============================================================

def load_inputs():

    print("\n[1/7] Loading optimization inputs...")

    jobs = pd.read_csv(INPUT_FILE)

    training_data = pd.read_csv(TRAIN_FILE)

    check_columns(
        jobs,
        [
            "job_id",
            "start_time",
            "run_time",
            "node_power_mean",
            "observed_energy_kwh",
        ] + RESOURCE_COLUMNS,
        "Optimization input"
    )

    check_columns(
        training_data,
        ["start_time", "node_power_mean"]
        + FEATURE_COLUMNS,
        "Power training data"
    )

    # Parse timestamps.
    jobs["start_time"] = pd.to_datetime(
        jobs["start_time"],
        utc=True,
        errors="coerce"
    )

    training_data["start_time"] = pd.to_datetime(
        training_data["start_time"],
        utc=True,
        errors="coerce"
    )

    jobs = jobs.dropna(
        subset=["start_time"]
    ).copy()

    training_data = training_data.dropna(
        subset=["start_time"]
    ).copy()

    # Convert model input features to numeric.
    for col in FEATURE_COLUMNS:

        jobs[col] = pd.to_numeric(
            jobs[col],
            errors="coerce"
        )

        training_data[col] = pd.to_numeric(
            training_data[col],
            errors="coerce"
        )

    jobs["node_power_mean"] = pd.to_numeric(
        jobs["node_power_mean"],
        errors="coerce"
    )

    jobs["run_time"] = pd.to_numeric(
        jobs["run_time"],
        errors="coerce"
    )

    jobs["observed_energy_kwh"] = pd.to_numeric(
        jobs["observed_energy_kwh"],
        errors="coerce"
    )

    jobs = jobs.dropna(
        subset=FEATURE_COLUMNS
        + [
            "node_power_mean",
            "run_time",
            "observed_energy_kwh",
        ]
    ).copy()

    training_data = training_data.dropna(
        subset=FEATURE_COLUMNS
        + ["node_power_mean"]
    ).copy()

    jobs = jobs[
        (jobs["run_time"] > 0)
        & (jobs["num_nodes_alloc"] > 0)
        & (jobs["num_cores_alloc"] >= 0)
        & (jobs["num_gpus_alloc"] >= 0)
        & (jobs["mem_alloc"] >= 0)
        & (jobs["node_power_mean"] >= 0)
        & (jobs["observed_energy_kwh"] >= 0)
    ].copy()

    training_data = training_data[
        (training_data["num_nodes_alloc"] > 0)
        & (training_data["node_power_mean"] >= 0)
    ].copy()

    jobs = jobs.sort_values(
        "start_time",
        kind="mergesort"
    ).reset_index(drop=True)

    training_data = training_data.sort_values(
        "start_time",
        kind="mergesort"
    ).reset_index(drop=True)

    print("Optimization jobs:", len(jobs))
    print("Pretrained model training rows:", len(training_data))

    return jobs, training_data


# ============================================================
# 4. LOAD SELECTED GLOBAL XGBOOST MODEL
# ============================================================

def load_model():

    print("\n[2/7] Loading selected Global XGBoost model...")

    model = joblib.load(MODEL_FILE)

    if not hasattr(model, "predict"):
        raise TypeError(
            "Loaded model does not support predict()."
        )

    print(
        "Model loaded:",
        type(model).__name__
    )

    return model


# ============================================================
# 5. CHRONOLOGICAL SPLIT OF ELIGIBLE JOBS
# ============================================================


def chronological_split(jobs, training_data):

    print("\n[3/7] Creating timestamp-safe chronological split...")

    jobs = jobs.sort_values(
        ["start_time", "job_id"],
        kind="mergesort"
    ).reset_index(drop=True)

    unique_times = np.sort(
        jobs["start_time"].dropna().unique()
    )

    if len(unique_times) < 2:
        raise ValueError(
            "Not enough unique timestamps for chronological splitting."
        )

    split_index = int(len(unique_times) * 0.80)

    split_index = max(
        1,
        min(split_index, len(unique_times) - 1)
    )

    cutoff = unique_times[split_index - 1]

    optimization_train = jobs[
        jobs["start_time"] <= cutoff
    ].copy()

    optimization_test = jobs[
        jobs["start_time"] > cutoff
    ].copy()

    if optimization_train.empty or optimization_test.empty:
        raise ValueError(
            "Chronological split produced an empty partition."
        )

    print(
        "Pretrained model training rows:",
        len(training_data)
    )

    print(
        "Unique timestamps:",
        len(unique_times)
    )

    print(
        "Optimization training jobs:",
        len(optimization_train)
    )

    print(
        "Optimization test jobs:",
        len(optimization_test)
    )

    print(
        "Optimization training end:",
        optimization_train["start_time"].max()
    )

    print(
        "Optimization test start:",
        optimization_test["start_time"].min()
    )

    print(
        "Optimization test end:",
        optimization_test["start_time"].max()
    )

    # All equal timestamps must stay in one partition.
    assert (
        optimization_train["start_time"].max()
        < optimization_test["start_time"].min()
    )

    return optimization_train, optimization_test, cutoff



# ============================================================
# 6. BUILD TRAINING-ONLY CONFIGURATION CATALOGUE
# ============================================================

def build_catalogue(optimization_train):

    print("\n[4/7] Building training-only configuration catalogue...")

    catalogue = (
        optimization_train.groupby(
            RESOURCE_COLUMNS,
            dropna=False
        )
        .size()
        .reset_index(name="training_job_count")
    )

    total_configurations = len(catalogue)

    catalogue = catalogue[
        catalogue["training_job_count"]
        >= MIN_CONFIG_SUPPORT
    ].copy()

    catalogue = catalogue.reset_index(drop=True)

    print(
        "All training configurations:",
        total_configurations
    )

    print(
        "Configurations with minimum support:",
        len(catalogue)
    )

    print(
        "Minimum jobs per configuration:",
        MIN_CONFIG_SUPPORT
    )

    if catalogue.empty:

        raise ValueError(
            "No configurations meet minimum support."
        )

    return catalogue


# ============================================================
# 7. MODEL FEATURE RANGE VALIDATION
# ============================================================

def feature_ranges(training_data):

    ranges = {}

    for col in FEATURE_COLUMNS:

        ranges[col] = (
            float(training_data[col].min()),
            float(training_data[col].max())
        )

    return ranges


def within_training_range(row, ranges):

    for col in FEATURE_COLUMNS:

        value = row[col]

        low, high = ranges[col]

        if pd.isna(value):
            return False

        if value < low or value > high:
            return False

    return True


# ============================================================
# 8. POWER PREDICTION
# ============================================================

def predict_power(model, data):

    X = data[FEATURE_COLUMNS].copy()

    predictions = np.asarray(
        model.predict(X)
    ).reshape(-1)

    if not np.isfinite(predictions).all():

        raise ValueError(
            "Model generated non-finite predictions."
        )

    return predictions


# ============================================================
# 9. CONSTRAINED OPTIMIZATION
# ============================================================

def optimize_jobs(
    optimization_test,
    catalogue,
    model,
    ranges
):

    print("\n[5/7] Evaluating constrained configurations...")

    results = []

    group_columns = RESOURCE_COLUMNS + TIME_COLUMNS

    grouped = optimization_test.groupby(
        group_columns,
        sort=False,
        dropna=False
    )

    total_groups = len(grouped)

    print(
        "Allocation-time groups:",
        total_groups
    )

    for group_number, (key, group) in enumerate(
        grouped,
        start=1
    ):

        baseline = dict(
            zip(group_columns, key)
        )

        baseline_row = pd.DataFrame(
            [baseline]
        )

        baseline_supported = within_training_range(
            baseline,
            ranges
        )

        if baseline_supported:

            baseline_prediction = float(
                predict_power(
                    model,
                    baseline_row
                )[0]
            )

        else:

            baseline_prediction = np.nan

        # A candidate cannot have fewer allocated resources
        # than the historical allocation.
        feasible = catalogue.copy()

        for col in RESOURCE_COLUMNS:

            feasible = feasible[
                feasible[col] >= baseline[col]
            ]

        if feasible.empty or not baseline_supported:

            selected = {
                col: baseline[col]
                for col in RESOURCE_COLUMNS
            }

            selected_prediction = baseline_prediction

            if baseline_supported:

                status = (
                    "no_supported_candidate_hold_baseline"
                )

            else:

                status = (
                    "baseline_outside_training_range"
                )

        else:

            candidate_features = feasible[
                RESOURCE_COLUMNS
            ].copy()

            for col in TIME_COLUMNS:

                candidate_features[col] = baseline[col]

            # Remove candidate configurations outside
            # the training feature ranges.
            supported_mask = []

            for _, candidate in candidate_features.iterrows():

                supported_mask.append(
                    within_training_range(
                        candidate.to_dict(),
                        ranges
                    )
                )

            supported_mask = np.asarray(
                supported_mask,
                dtype=bool
            )

            feasible = feasible.loc[
                supported_mask
            ].reset_index(drop=True)

            candidate_features = candidate_features.loc[
                supported_mask
            ].reset_index(drop=True)

            if feasible.empty:

                selected = {
                    col: baseline[col]
                    for col in RESOURCE_COLUMNS
                }

                selected_prediction = baseline_prediction

                status = (
                    "no_in_range_candidate_hold_baseline"
                )

            else:

                predictions = predict_power(
                    model,
                    candidate_features
                )

                best_index = int(
                    np.argmin(predictions)
                )

                selected_row = feasible.iloc[
                    best_index
                ]

                selected = {
                    col: float(selected_row[col])
                    for col in RESOURCE_COLUMNS
                }

                selected_prediction = float(
                    predictions[best_index]
                )

                status = "candidate_selected"

                # Final resource constraint verification.
                for col in RESOURCE_COLUMNS:

                    if selected[col] < baseline[col]:

                        raise RuntimeError(
                            f"Resource constraint violated: {col}"
                        )

        if (
            np.isfinite(baseline_prediction)
            and baseline_prediction != 0
            and np.isfinite(selected_prediction)
        ):

            predicted_change_w = (
                selected_prediction - baseline_prediction
            )

            predicted_change_pct = (
                predicted_change_w
                / baseline_prediction
            ) * 100.0

        else:

            predicted_change_w = np.nan
            predicted_change_pct = np.nan

        # Store results for every job in this group.
        for _, job in group.iterrows():

            row = {
                "job_id": job["job_id"],
                "start_time": job["start_time"],
                "actual_runtime_seconds": job["run_time"],
                "actual_power_w": job["node_power_mean"],
                "actual_observed_energy_kwh": (
                    job["observed_energy_kwh"]
                ),
                "baseline_predicted_power_w": (
                    baseline_prediction
                ),
                "selected_predicted_power_w": (
                    selected_prediction
                ),
                "predicted_power_change_w": (
                    predicted_change_w
                ),
                "predicted_power_change_pct": (
                    predicted_change_pct
                ),
                "optimization_status": status,
            }

            for col in RESOURCE_COLUMNS:

                row[f"baseline_{col}"] = baseline[col]

                row[f"selected_{col}"] = selected[col]

                row[f"change_{col}"] = (
                    selected[col] - baseline[col]
                )

            row["baseline_thermal_proxy_kw"] = (
                baseline_prediction / 1000.0
                if np.isfinite(baseline_prediction)
                else np.nan
            )

            row["selected_thermal_proxy_kw"] = (
                selected_prediction / 1000.0
                if np.isfinite(selected_prediction)
                else np.nan
            )

            results.append(row)

        if group_number % 100 == 0:

            print(
                f"Processed {group_number}/{total_groups} groups"
            )

    result_df = pd.DataFrame(results)

    print(
        "Evaluation jobs completed:",
        len(result_df)
    )

    return result_df


# ============================================================
# 10. EVALUATION
# ============================================================

def evaluate_results(results):

    print("\n[6/7] Evaluating optimization results...")

    valid = results[
        results["baseline_predicted_power_w"].notna()
        & results["selected_predicted_power_w"].notna()
    ].copy()

    if valid.empty:

        raise ValueError(
            "No valid predictions available for evaluation."
        )

    actual_valid = results[
        results["actual_power_w"].notna()
        & results["baseline_predicted_power_w"].notna()
    ].copy()

    baseline_mae = np.mean(
        np.abs(
            actual_valid["actual_power_w"]
            - actual_valid["baseline_predicted_power_w"]
        )
    )

    baseline_rmse = np.sqrt(
        np.mean(
            (
                actual_valid["actual_power_w"]
                - actual_valid["baseline_predicted_power_w"]
            ) ** 2
        )
    )

    summary = {

        "test_jobs": len(results),

        "supported_prediction_jobs": len(valid),

        "unsupported_jobs": (
            len(results) - len(valid)
        ),

        "candidate_selected_jobs": int(
            (
                results["optimization_status"]
                == "candidate_selected"
            ).sum()
        ),

        "baseline_hold_jobs": int(
            results["optimization_status"]
            .str.startswith("no_supported_candidate")
            .sum()
        ),

        "out_of_range_jobs": int(
            (
                results["optimization_status"]
                == "baseline_outside_training_range"
            ).sum()
        ),

        "unique_baseline_configurations": (
            results[
                [
                    f"baseline_{c}"
                    for c in RESOURCE_COLUMNS
                ]
            ].drop_duplicates().shape[0]
        ),

        "unique_selected_configurations": (
            results[
                [
                    f"selected_{c}"
                    for c in RESOURCE_COLUMNS
                ]
            ].drop_duplicates().shape[0]
        ),

        "baseline_model_mae_w": baseline_mae,

        "baseline_model_rmse_w": baseline_rmse,

        "mean_predicted_power_change_w": (
            valid["predicted_power_change_w"].mean()
        ),

        "median_predicted_power_change_pct": (
            valid["predicted_power_change_pct"].median()
        ),

        "jobs_with_predicted_power_reduction": int(
            (
                valid["predicted_power_change_w"] < 0
            ).sum()
        ),

        "jobs_with_predicted_power_increase": int(
            (
                valid["predicted_power_change_w"] > 0
            ).sum()
        ),

        "jobs_with_unchanged_predicted_power": int(
            (
                valid["predicted_power_change_w"] == 0
            ).sum()
        ),

        "cooling_energy_savings_measured": False,

        "counterfactual_runtime_measured": False,
    }

    summary_df = pd.DataFrame(
        list(summary.items()),
        columns=["metric", "value"]
    )

    return summary_df


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 70)
    print("PM100 CONSTRAINED RESOURCE OPTIMIZATION V1")
    print("=" * 70)

    check_files()

    jobs, training_data = load_inputs()

    model = load_model()

    (
        optimization_train,
        optimization_test,
        cutoff
    ) = chronological_split(
        jobs,
        training_data
    )

    # IMPORTANT:
    # The configuration catalogue is built ONLY from
    # the optimization training period.
    catalogue = build_catalogue(
        optimization_train
    )

    ranges = feature_ranges(
        training_data
    )

    results = optimize_jobs(
        optimization_test,
        catalogue,
        model,
        ranges
    )

    summary = evaluate_results(
        results
    )

    print("\n[7/7] Saving optimization outputs...")

    results_path = (
        OUTPUT_DIR
        / "pm100_optimization_v1_job_results.csv"
    )

    summary_path = (
        OUTPUT_DIR
        / "pm100_optimization_v1_summary.csv"
    )

    catalogue_path = (
        OUTPUT_DIR
        / "pm100_optimization_v1_training_catalogue.csv"
    )

    split_path = (
        OUTPUT_DIR
        / "pm100_optimization_v1_split_summary.csv"
    )

    results.to_csv(
        results_path,
        index=False
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    catalogue.to_csv(
        catalogue_path,
        index=False
    )

    split_summary = pd.DataFrame([
        {
            "dataset": "optimization_training",
            "jobs": len(optimization_train),
            "start_time": optimization_train["start_time"].min(),
            "end_time": optimization_train["start_time"].max(),
        },
        {
            "dataset": "optimization_testing",
            "jobs": len(optimization_test),
            "start_time": optimization_test["start_time"].min(),
            "end_time": optimization_test["start_time"].max(),
        },
    ])

    split_summary.to_csv(
        split_path,
        index=False
    )

    print("\n" + "=" * 70)
    print("OPTIMIZATION V1 COMPLETED")
    print("=" * 70)

    print("\nOptimization cutoff:", cutoff)

    print("\nEvaluation summary:")

    print(
        summary.to_string(index=False)
    )

    print("\nSaved files:")

    print(results_path)
    print(summary_path)
    print(catalogue_path)
    print(split_path)

    print("\nIMPORTANT INTERPRETATION:")

    print(
        "Selected configurations are hypothetical alternatives."
    )

    print(
        "Power changes are model predictions, not measured savings."
    )

    print(
        "Execution time under alternative allocations is unknown."
    )

    print(
        "The pretrained power model was trained on the broader "
        "PM100 training dataset. The optimization split does not "
        "make that model independent of the held-out jobs."
    )


if __name__ == "__main__":

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning
    )

    try:

        main()

    except Exception as error:

        print("\nERROR:", error)

        sys.exit(1)
