
from pathlib import Path
import sys
import warnings

import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (
    ROOT / "reports" / "optimization_v1"
    / "pm100_optimization_job_inputs.csv"
)

OUTPUT_DIR = (
    ROOT / "reports"
    / "resource_optimization_v1_validation"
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

TARGET_COLUMN = "node_power_mean"

TRAIN_FRACTION = 0.80

MIN_CONFIG_SUPPORT = 20

RANDOM_SEED = 42


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    print("\n[1/8] Loading eligible PM100 jobs...")

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    required = [
        "job_id",
        "start_time",
        "run_time",
        "node_power_mean",
        "observed_energy_kwh",
    ] + FEATURE_COLUMNS

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["start_time"] = pd.to_datetime(
        df["start_time"],
        utc=True,
        errors="coerce"
    )

    numeric_columns = FEATURE_COLUMNS + [
        TARGET_COLUMN,
        "run_time",
        "observed_energy_kwh",
    ]

    for col in numeric_columns:

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df = df.dropna(
        subset=["start_time"] + numeric_columns
    ).copy()

    df = df[
        (df["num_nodes_alloc"] > 0)
        & (df["num_cores_alloc"] >= 0)
        & (df["num_gpus_alloc"] >= 0)
        & (df["mem_alloc"] >= 0)
        & (df[TARGET_COLUMN] >= 0)
        & (df["run_time"] > 0)
    ].copy()

    df = df.sort_values(
        ["start_time", "job_id"],
        kind="mergesort"
    ).reset_index(drop=True)

    if df["job_id"].duplicated().any():
        raise ValueError(
            "Duplicate job IDs found."
        )

    print("Eligible jobs:", len(df))
    print("Unique timestamps:", df["start_time"].nunique())

    return df


# ============================================================
# 3. CHRONOLOGICAL SPLIT
# ============================================================

def chronological_split(df):

    print("\n[2/8] Creating timestamp-safe 80/20 split...")

    unique_times = np.sort(
        df["start_time"].unique()
    )

    if len(unique_times) < 2:
        raise ValueError(
            "Insufficient unique timestamps."
        )

    split_index = int(
        len(unique_times) * TRAIN_FRACTION
    )

    split_index = max(
        1,
        min(split_index, len(unique_times) - 1)
    )

    cutoff = unique_times[split_index - 1]

    train_df = df[
        df["start_time"] <= cutoff
    ].copy()

    test_df = df[
        df["start_time"] > cutoff
    ].copy()

    if train_df.empty or test_df.empty:
        raise ValueError(
            "Chronological split produced an empty partition."
        )

    if (
        train_df["start_time"].max()
        >= test_df["start_time"].min()
    ):
        raise ValueError(
            "Timestamp leakage detected."
        )

    print("Training jobs:", len(train_df))
    print("Testing jobs:", len(test_df))
    print("Training end:", train_df["start_time"].max())
    print("Testing start:", test_df["start_time"].min())
    print("Testing end:", test_df["start_time"].max())

    split_summary = pd.DataFrame([
        {
            "dataset": "training",
            "jobs": len(train_df),
            "start_time": train_df["start_time"].min(),
            "end_time": train_df["start_time"].max(),
        },
        {
            "dataset": "testing",
            "jobs": len(test_df),
            "start_time": test_df["start_time"].min(),
            "end_time": test_df["start_time"].max(),
        },
    ])

    split_summary.to_csv(
        OUTPUT_DIR / "validation_split_summary.csv",
        index=False
    )

    return train_df, test_df


# ============================================================
# 4. TRAIN FRESH POWER MODEL
# ============================================================

def train_power_model(train_df):

    print("\n[3/8] Training fresh evaluation-specific XGBoost...")

    X_train = train_df[FEATURE_COLUMNS].copy()

    y_train = train_df[TARGET_COLUMN].copy()

    model = XGBRegressor(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=0,
        reg_lambda=1,
        objective="reg:squarederror",
        random_state=RANDOM_SEED,
        n_jobs=-1,
        tree_method="hist",
        verbosity=0,
    )

    model.fit(
        X_train,
        y_train
    )

    model_path = (
        OUTPUT_DIR
        / "pm100_optimization_validation_xgboost.pkl"
    )

    joblib.dump(
        model,
        model_path
    )

    print("Fresh model trained.")
    print("Model saved:", model_path)

    return model


# ============================================================
# 5. EVALUATE POWER MODEL
# ============================================================

def evaluate_power_model(model, test_df):

    print("\n[4/8] Evaluating fresh model on held-out jobs...")

    X_test = test_df[FEATURE_COLUMNS]

    y_test = test_df[TARGET_COLUMN].to_numpy()

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    prediction_results = pd.DataFrame({
        "job_id": test_df["job_id"].values,
        "start_time": test_df["start_time"].values,
        "actual_power_w": y_test,
        "predicted_power_w": predictions,
        "absolute_error_w": np.abs(
            y_test - predictions
        ),
    })

    metrics = pd.DataFrame([
        {
            "metric": "test_jobs",
            "value": len(test_df)
        },
        {
            "metric": "MAE_W",
            "value": mae
        },
        {
            "metric": "RMSE_W",
            "value": rmse
        },
        {
            "metric": "R2",
            "value": r2
        },
    ])

    prediction_results.to_csv(
        OUTPUT_DIR / "heldout_power_predictions.csv",
        index=False
    )

    metrics.to_csv(
        OUTPUT_DIR / "heldout_power_model_metrics.csv",
        index=False
    )

    print("Test MAE:", round(mae, 4), "W")
    print("Test RMSE:", round(rmse, 4), "W")
    print("Test R2:", round(r2, 6))

    return metrics


# ============================================================
# 6. BUILD TRAINING-ONLY CONFIGURATION CATALOGUE
# ============================================================

def build_catalogue(train_df):

    print("\n[5/8] Building training-only configuration catalogue...")

    catalogue = (
        train_df.groupby(
            RESOURCE_COLUMNS,
            dropna=False
        )
        .size()
        .reset_index(name="training_job_count")
    )

    total = len(catalogue)

    catalogue = catalogue[
        catalogue["training_job_count"]
        >= MIN_CONFIG_SUPPORT
    ].copy()

    catalogue = catalogue.reset_index(drop=True)

    print("Total training configurations:", total)

    print(
        "Configurations with at least",
        MIN_CONFIG_SUPPORT,
        "jobs:",
        len(catalogue)
    )

    if catalogue.empty:
        raise ValueError(
            "No supported resource configurations found."
        )

    catalogue.to_csv(
        OUTPUT_DIR / "validation_training_catalogue.csv",
        index=False
    )

    return catalogue


# ============================================================
# 7. TRAINING FEATURE RANGE CHECK
# ============================================================

def get_feature_ranges(train_df):

    ranges = {}

    for col in FEATURE_COLUMNS:

        ranges[col] = (
            float(train_df[col].min()),
            float(train_df[col].max())
        )

    return ranges


def is_supported(row, ranges):

    for col in FEATURE_COLUMNS:

        value = row[col]

        low, high = ranges[col]

        if pd.isna(value):
            return False

        if value < low or value > high:
            return False

    return True


# ============================================================
# 8. PREDICTION HELPER
# ============================================================

def predict_candidates(model, candidates):

    X = candidates[FEATURE_COLUMNS].copy()

    predictions = model.predict(X)

    predictions = np.asarray(
        predictions
    ).reshape(-1)

    if not np.isfinite(predictions).all():
        raise ValueError(
            "Non-finite candidate prediction detected."
        )

    return predictions


# ============================================================
# 9. RESOURCE-CONSTRAINED OPTIMIZATION
# ============================================================

def optimize_test_jobs(
    test_df,
    catalogue,
    model,
    ranges
):

    print("\n[6/8] Running held-out constrained optimization...")

    results = []

    group_columns = RESOURCE_COLUMNS + TIME_COLUMNS

    grouped = test_df.groupby(
        group_columns,
        sort=False,
        dropna=False
    )

    total_groups = len(grouped)

    print("Allocation-time groups:", total_groups)

    for group_number, (key, group) in enumerate(
        grouped,
        start=1
    ):

        baseline = dict(
            zip(group_columns, key)
        )

        # The historical allocation must be represented
        # by at least MIN_CONFIG_SUPPORT training jobs.
        baseline_match = catalogue.copy()

        for col in RESOURCE_COLUMNS:

            baseline_match = baseline_match[
                baseline_match[col] == baseline[col]
            ]

        baseline_config_supported = (
            not baseline_match.empty
        )

        baseline_in_range = is_supported(
            baseline,
            ranges
        )

        if baseline_in_range:

            baseline_prediction = float(
                predict_candidates(
                    model,
                    pd.DataFrame([baseline])
                )[0]
            )

        else:

            baseline_prediction = np.nan

        selected = {
            col: baseline[col]
            for col in RESOURCE_COLUMNS
        }

        selected_prediction = baseline_prediction

        candidate_count = 0

        if not baseline_config_supported:

            status = "baseline_configuration_not_supported"

        elif not baseline_in_range:

            status = "baseline_outside_training_range"

        else:

            feasible = catalogue.copy()

            # Never reduce any historical resource allocation.
            for col in RESOURCE_COLUMNS:

                feasible = feasible[
                    feasible[col] >= baseline[col]
                ]

            candidate_features = feasible[
                RESOURCE_COLUMNS
            ].copy()

            for col in TIME_COLUMNS:

                candidate_features[col] = baseline[col]

            # Restrict candidates to training feature ranges.
            supported_mask = []

            for _, candidate in candidate_features.iterrows():

                supported_mask.append(
                    is_supported(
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

            candidate_count = len(feasible)

            if feasible.empty:

                status = "no_supported_candidate"

            else:

                # The baseline configuration is included because
                # it has already passed the training support check.
                predictions = predict_candidates(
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

                if all(
                    selected[col] == baseline[col]
                    for col in RESOURCE_COLUMNS
                ):

                    status = "historical_allocation_retained"

                else:

                    status = "alternative_configuration_selected"

        # Calculate prediction differences.
        if (
            np.isfinite(baseline_prediction)
            and np.isfinite(selected_prediction)
        ):

            change_w = (
                selected_prediction - baseline_prediction
            )

            if baseline_prediction != 0:

                change_pct = (
                    change_w / baseline_prediction
                ) * 100.0

            else:

                change_pct = np.nan

        else:

            change_w = np.nan
            change_pct = np.nan

        for _, job in group.iterrows():

            row = {

                "job_id": job["job_id"],

                "start_time": job["start_time"],

                "actual_runtime_seconds": job["run_time"],

                "actual_power_w": job[TARGET_COLUMN],

                "actual_observed_energy_kwh": (
                    job["observed_energy_kwh"]
                ),

                "baseline_predicted_power_w": (
                    baseline_prediction
                ),

                "selected_predicted_power_w": (
                    selected_prediction
                ),

                "predicted_power_change_w": change_w,

                "predicted_power_change_pct": change_pct,

                "candidate_count": candidate_count,

                "baseline_configuration_supported": (
                    baseline_config_supported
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

    print("Jobs evaluated:", len(result_df))

    return result_df


# ============================================================
# 10. OPTIMIZATION SUMMARY
# ============================================================

def summarize_optimization(results):

    print("\n[7/8] Creating optimization summary...")

    valid = results[
        results["baseline_predicted_power_w"].notna()
        & results["selected_predicted_power_w"].notna()
    ].copy()

    if valid.empty:
        raise ValueError(
            "No valid optimization predictions."
        )

    status_counts = (
        results["optimization_status"]
        .value_counts()
        .to_dict()
    )

    summary = {

        "test_jobs": len(results),

        "jobs_with_valid_predictions": len(valid),

        "jobs_without_valid_predictions": (
            len(results) - len(valid)
        ),

        "jobs_with_supported_baseline": int(
            results["baseline_configuration_supported"].sum()
        ),

        "jobs_with_alternative_selected": int(
            (
                results["optimization_status"]
                == "alternative_configuration_selected"
            ).sum()
        ),

        "jobs_retaining_historical_allocation": int(
            (
                results["optimization_status"]
                == "historical_allocation_retained"
            ).sum()
        ),

        "jobs_with_unsupported_baseline": int(
            (
                results["optimization_status"]
                == "baseline_configuration_not_supported"
            ).sum()
        ),

        "jobs_outside_feature_ranges": int(
            (
                results["optimization_status"]
                == "baseline_outside_training_range"
            ).sum()
        ),

        "mean_predicted_power_change_w": (
            valid["predicted_power_change_w"].mean()
        ),

        "median_predicted_power_change_w": (
            valid["predicted_power_change_w"].median()
        ),

        "mean_predicted_power_change_pct": (
            valid["predicted_power_change_pct"].mean()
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

        "measured_optimization_energy_savings": False,

        "counterfactual_runtime_available": False,

        "cooling_energy_savings_measured": False,
    }

    summary_df = pd.DataFrame(
        list(summary.items()),
        columns=["metric", "value"]
    )

    status_df = pd.DataFrame(
        list(status_counts.items()),
        columns=["optimization_status", "job_count"]
    )

    return summary_df, status_df


# ============================================================
# 11. MAIN
# ============================================================

def main():

    print("=" * 72)
    print("PM100 RESOURCE OPTIMIZATION V1 - INDEPENDENT VALIDATION")
    print("=" * 72)

    df = load_data()

    train_df, test_df = chronological_split(df)

    model = train_power_model(train_df)

    model_metrics = evaluate_power_model(
        model,
        test_df
    )

    catalogue = build_catalogue(
        train_df
    )

    ranges = get_feature_ranges(
        train_df
    )

    results = optimize_test_jobs(
        test_df,
        catalogue,
        model,
        ranges
    )

    summary, status_summary = summarize_optimization(
        results
    )

    print("\n[8/8] Saving validation results...")

    results.to_csv(
        OUTPUT_DIR / "optimization_validation_job_results.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT_DIR / "optimization_validation_summary.csv",
        index=False
    )

    status_summary.to_csv(
        OUTPUT_DIR / "optimization_validation_status_counts.csv",
        index=False
    )

    print("\n" + "=" * 72)
    print("INDEPENDENT OPTIMIZATION VALIDATION COMPLETED")
    print("=" * 72)

    print("\nPower model metrics:")
    print(model_metrics.to_string(index=False))

    print("\nOptimization summary:")
    print(summary.to_string(index=False))

    print("\nOptimization status counts:")
    print(status_summary.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR)

    print("\nIMPORTANT:")
    print(
        "The power model was trained only on the first 80% "
        "of eligible jobs."
    )
    print(
        "The final 20% was not used to train the model "
        "or configuration catalogue."
    )
    print(
        "Predicted alternative power is not measured power."
    )
    print(
        "Alternative execution time and job completion "
        "have not been established."
    )
    print(
        "No measured energy or cooling savings are claimed."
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
